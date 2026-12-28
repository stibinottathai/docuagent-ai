import asyncio
import json
import os
import re
import sys
import time
import uuid
from pathlib import Path

import chromadb
import streamlit as st
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_chroma import Chroma
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_openai import ChatOpenAI

from chunking import create_chunks, extract_text_from_pdf
from embeddings import MODEL_NAME

# Shared project paths and settings
DOCUMENTS_DIR = Path("documents")
CHAT_HISTORY_PATH = Path("chat_history.json")
CHROMA_DB_PATH = "chroma_db"
COLLECTION_NAME = "company_documents"
MCP_SERVER_PATH = str(Path(__file__).with_name("mcp_server.py").resolve())
TOP_K = 3
RECURSION_LIMIT = 15

# Clickable starter questions shown in the empty chat state
SUGGESTIONS = {
    ":blue[:material/event_available:] Annual leave & carryover": (
        "How many paid annual leave days do full-time employees receive, and how many can carry over?"
    ),
    ":green[:material/medical_services:] Sick leave policy": (
        "When is a medical certificate required for sick leave?"
    ),
    ":orange[:material/schedule:] Working hours & overtime": (
        "What are the standard working hours and overtime pay rules?"
    ),
    ":violet[:material/calculate:] Calculate leave balance": (
        "According to company policy, if I have used 7 annual leave days this year, how many do I have left?"
    ),
    ":material/apartment: Company name": "What is the name of our company?",
}

# Friendly labels for tools shown inside the step timeline
TOOL_DISPLAY = {
    "search_documents": (":material/search:", "Searched company documents"),
    "calculate_leave": (":material/calculate:", "Calculated remaining leave"),
    "get_company_name": (":material/apartment:", "Fetched company name"),
}

# Load OpenRouter credentials from .env
load_dotenv()


def get_llm_config() -> tuple[str, str, str]:
    api_key = os.getenv("OPENROUTER_API_KEY")
    base_url = os.getenv("OPENROUTER_BASE_URL")
    model = os.getenv("OPENROUTER_MODEL")
    if not api_key or not base_url or not model:
        raise ValueError(
            "Missing OPENROUTER_API_KEY, OPENROUTER_BASE_URL, or OPENROUTER_MODEL in .env"
        )
    return api_key, base_url, model


@st.cache_resource
def load_embeddings() -> HuggingFaceEmbeddings:
    """Load the MiniLM embedding model once and reuse it across reruns."""
    return HuggingFaceEmbeddings(model_name=MODEL_NAME)


@st.cache_resource
def load_vector_store() -> Chroma:
    """Connect to the existing persistent ChromaDB collection once."""
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=load_embeddings(),
        persist_directory=CHROMA_DB_PATH,
    )


def get_collection_count() -> int:
    """Return the total number of chunks currently stored in ChromaDB."""
    client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
    collection = client.get_or_create_collection(name=COLLECTION_NAME)
    return collection.count()


def index_pdf(pdf_path: Path) -> int:
    """Extract text, chunk, embed, and upsert a PDF into ChromaDB."""
    text = extract_text_from_pdf(pdf_path)
    chunks = create_chunks(text)
    if not chunks:
        return 0

    embeddings = load_embeddings().embed_documents(chunks)
    ids = [f"{pdf_path.stem}_chunk_{i}" for i in range(1, len(chunks) + 1)]
    metadatas = [{"filename": pdf_path.name} for _ in chunks]

    client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
    collection = client.get_or_create_collection(name=COLLECTION_NAME)
    collection.upsert(
        ids=ids,
        documents=chunks,
        embeddings=embeddings,
        metadatas=metadatas,
    )
    return len(chunks)


def delete_document(pdf_name: str) -> int:
    """Remove a PDF from documents/ and delete its chunks from ChromaDB."""
    safe_name = Path(pdf_name).name
    pdf_path = DOCUMENTS_DIR / safe_name

    client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
    collection = client.get_or_create_collection(name=COLLECTION_NAME)
    before_count = collection.count()
    collection.delete(where={"filename": safe_name})
    removed_chunks = max(0, before_count - collection.count())

    if pdf_path.exists():
        pdf_path.unlink()

    return removed_chunks


@st.dialog("Delete document")
def confirm_delete_document(pdf_name: str) -> None:
    st.markdown(
        f"Remove **`{pdf_name}`** from `documents/` and delete its indexed chunks from ChromaDB?"
    )
    cancel_col, delete_col = st.columns(2, gap="small")
    if cancel_col.button("Cancel", width="stretch"):
        st.rerun()
    if delete_col.button(
        "Delete", icon=":material/delete:", type="primary", width="stretch"
    ):
        removed = delete_document(pdf_name)
        st.toast(f"Deleted {pdf_name} ({removed} chunks removed).", icon=":material/delete:")
        st.rerun()


def format_tool_result(content) -> str:
    """Convert ToolMessage content (str or MCP content blocks) into readable text."""
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    return str(content)


def build_rag_tool():
    """Create the LangChain RAG tool backed by our ChromaDB retriever."""
    retriever = load_vector_store().as_retriever(search_kwargs={"k": TOP_K})

    @tool
    def search_documents(query: str) -> str:
        """Search uploaded company policy PDFs and return relevant excerpts with source filenames."""
        docs = retriever.invoke(query)
        if not docs:
            return "No relevant documents found."

        parts = []
        for doc in docs:
            filename = doc.metadata.get("filename", "unknown")
            parts.append(f"[Source: {filename}]\n{doc.page_content}")
        return "\n\n".join(parts)

    return search_documents


async def run_agent_async(
    history: list[dict],
) -> tuple[str, list[str], list[dict], float, int | None]:
    """Discover MCP tools, run the LangGraph-powered agent, and collect metrics."""
    api_key, base_url, model = get_llm_config()
    start_time = time.perf_counter()

    # Connect to mcp_server.py over stdio and discover its tools
    mcp_client = MultiServerMCPClient(
        {
            "docuagent": {
                "command": sys.executable,
                "args": [MCP_SERVER_PATH],
                "transport": "stdio",
            }
        }
    )
    mcp_tools = await mcp_client.get_tools()

    # Combine RAG retrieval tool with discovered MCP tools
    rag_tool = build_rag_tool()
    tools = [rag_tool, *mcp_tools]

    llm = ChatOpenAI(
        model=model,
        api_key=api_key,
        base_url=base_url,
    )

    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=(
            "You are DocuAgent AI, a helpful company policy assistant. "
            "Use search_documents to find information from uploaded PDF documents, "
            "and use the MCP tools (such as get_company_name and calculate_leave) "
            "when relevant. Answer policy questions only from retrieved document "
            "context and mention the source filename."
        ),
    )

    input_messages = [
        {"role": msg["role"], "content": msg["content"]} for msg in history
    ]

    result = await agent.ainvoke(
        {"messages": input_messages},
        config={"recursion_limit": RECURSION_LIMIT},
    )

    elapsed = time.perf_counter() - start_time

    # Inspect only the messages generated during this turn
    new_messages = result["messages"][len(input_messages) :]
    tool_logs = []
    calls_by_id = {}
    sources = set()
    total_tokens = 0
    found_tokens = False

    for message in new_messages:
        if isinstance(message, AIMessage) and message.usage_metadata:
            found_tokens = True
            total_tokens += message.usage_metadata.get("total_tokens", 0)

        for call in getattr(message, "tool_calls", None) or []:
            log_entry = {
                "name": call["name"],
                "args": call["args"],
                "result": "",
            }
            tool_logs.append(log_entry)
            if call.get("id"):
                calls_by_id[call["id"]] = log_entry

        if isinstance(message, ToolMessage):
            result_text = format_tool_result(message.content)
            if message.tool_call_id in calls_by_id:
                calls_by_id[message.tool_call_id]["result"] = result_text
            else:
                tool_logs.append(
                    {"name": message.name or "tool", "args": {}, "result": result_text}
                )

            if message.name == "search_documents":
                for match in re.findall(r"\[Source:\s*([^\]]+)\]", result_text):
                    sources.add(match.strip())

    final_answer = result["messages"][-1].content
    token_count = total_tokens if found_tokens else None
    return final_answer, sorted(sources), tool_logs, elapsed, token_count


def format_status_label(tool_logs: list[dict], elapsed: float) -> str:
    """Build a concise summary label for the collapsible agent step timeline."""
    count = len(tool_logs)
    tool_word = "tool" if count == 1 else "tools"
    if count > 0:
        return f"Used {count} {tool_word} in {elapsed:.1f}s"
    return f"Thought for {elapsed:.1f}s"


def render_tool_timeline(tool_logs: list[dict], elapsed: float) -> None:
    """Render tool calls as a compact expandable timeline with nested step nodes."""
    if not tool_logs:
        return

    with st.status(
        format_status_label(tool_logs, elapsed),
        type="compact",
        state="complete",
    ):
        for log in tool_logs:
            icon, title = TOOL_DISPLAY.get(
                log["name"], (":material/build:", f"Ran {log['name']}")
            )
            with st.status(f"{icon} {title}", type="step", state="complete"):
                if log["args"]:
                    st.caption("Arguments")
                    st.code(json.dumps(log["args"], indent=2), language="json")
                if log["result"]:
                    st.caption("Output")
                    st.text(log["result"])


def render_answer_footer(
    sources: list[str],
    elapsed: float | None,
    tokens: int | None,
    msg_id: str | None = None,
) -> None:
    """Render source filename badges, timing/token metadata, and optional feedback."""
    if sources:
        with st.container(horizontal=True, gap="xsmall"):
            for source in sources:
                st.badge(source, icon=":material/description:", color="blue")

    meta_parts = []
    if elapsed is not None:
        meta_parts.append(f"{elapsed:.1f}s")
    if tokens is not None:
        meta_parts.append(f"{tokens:,} tokens")

    if msg_id is not None or meta_parts:
        with st.container(horizontal=True, vertical_alignment="center", gap="small"):
            if msg_id is not None:
                st.feedback(
                    "thumbs",
                    key=f"feedback_{msg_id}",
                    persist_state="session",
                )
            if meta_parts:
                st.caption(" · ".join(meta_parts))


def load_chats() -> dict[str, list[dict]]:
    """Load saved conversations from chat_history.json if it exists."""
    if not CHAT_HISTORY_PATH.exists():
        return {}
    try:
        data = json.loads(CHAT_HISTORY_PATH.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return {
                str(chat_id): msgs
                for chat_id, msgs in data.items()
                if isinstance(msgs, list)
            }
    except (OSError, json.JSONDecodeError):
        pass
    return {}


def write_chats_atomic(chats: dict[str, list[dict]]) -> None:
    """Atomically write non-empty conversations to chat_history.json."""
    non_empty = {chat_id: msgs for chat_id, msgs in chats.items() if msgs}
    tmp_path = CHAT_HISTORY_PATH.with_suffix(".tmp")
    tmp_path.write_text(
        json.dumps(non_empty, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    os.replace(tmp_path, CHAT_HISTORY_PATH)


def save_single_chat(chat_id: str, messages: list[dict]) -> dict[str, list[dict]]:
    """Merge one updated chat into the latest chat_history.json so other tabs/chats are never wiped."""
    disk_chats = load_chats()
    if messages:
        disk_chats.pop(chat_id, None)
        disk_chats[chat_id] = messages  # Move to end = most recent first
    write_chats_atomic(disk_chats)
    return disk_chats


def remove_single_chat(chat_id: str) -> dict[str, list[dict]]:
    """Delete one chat from the latest chat_history.json without overwriting other chats."""
    disk_chats = load_chats()
    disk_chats.pop(chat_id, None)
    write_chats_atomic(disk_chats)
    return disk_chats


def chat_title(messages: list[dict]) -> str:
    """Derive a short sidebar title from the first user message in a chat."""
    for msg in messages:
        if msg.get("role") == "user" and msg.get("content"):
            text = " ".join(msg["content"].split())
            return text[:34] + ("…" if len(text) > 34 else "")
    return "New conversation"


def open_chat(chat_id: str) -> None:
    st.session_state.chat_id = chat_id
    st.session_state.pop("retry_last", None)


def new_chat() -> None:
    chats = st.session_state.chats
    if chats.get(st.session_state.chat_id):
        new_id = uuid.uuid4().hex
        chats[new_id] = []
        st.session_state.chat_id = new_id
    st.session_state.pop("retry_last", None)


def delete_chat(chat_id: str) -> None:
    disk_chats = remove_single_chat(chat_id)
    st.session_state.chats = disk_chats
    if st.session_state.chat_id == chat_id or st.session_state.chat_id not in disk_chats:
        if disk_chats:
            st.session_state.chat_id = next(reversed(disk_chats))
        else:
            new_id = uuid.uuid4().hex
            st.session_state.chats[new_id] = []
            st.session_state.chat_id = new_id
    st.session_state.pop("retry_last", None)


def queue_retry() -> None:
    st.session_state.retry_last = True


# --- Page configuration ---
st.set_page_config(
    page_title="DocuAgent AI",
    page_icon=":material/auto_awesome:",
    layout="centered",
    initial_sidebar_state="expanded",
)

# --- Sync session state with chat_history.json on every rerun ---
disk_chats = load_chats()
if "chat_id" not in st.session_state:
    new_id = uuid.uuid4().hex
    st.session_state.chat_id = new_id

open_id: str = st.session_state.chat_id
# Keep the active empty draft chat in memory while showing all saved chats from disk
if open_id not in disk_chats:
    disk_chats[open_id] = []
st.session_state.chats = disk_chats

chats: dict[str, list[dict]] = st.session_state.chats
history: list[dict] = chats[open_id]

DOCUMENTS_DIR.mkdir(exist_ok=True)
pdf_files = sorted(DOCUMENTS_DIR.glob("*.pdf"))
chunk_count = get_collection_count()
active_model = os.getenv("OPENROUTER_MODEL", "Not configured")
short_model = active_model.split("/")[-1] if "/" in active_model else active_model

# --- Sidebar: chat history, knowledge base & workspace controls ---
with st.sidebar:
    st.markdown("### :material/auto_awesome: DocuAgent AI")
    st.caption("Policy search, RAG, and MCP tools")

    st.button(
        "New chat",
        icon=":material/edit_square:",
        width="stretch",
        on_click=new_chat,
        disabled=not history,
    )

    # Saved conversations list (most recent first)
    saved_items = [(cid, msgs) for cid, msgs in reversed(chats.items()) if msgs]
    st.markdown(f"**:material/history: Chat history ({len(saved_items)})**")
    if saved_items:
        list_height = 240 if len(saved_items) > 5 else "content"
        with st.container(border=True, gap=None, height=list_height):
            for cid, msgs in saved_items:
                title = chat_title(msgs)
                label = f"**{title}**" if cid == open_id else title
                title_col, del_col = st.columns(
                    [5, 1], vertical_alignment="center", gap="xsmall"
                )
                title_col.button(
                    label,
                    type="tertiary",
                    wrap=False,
                    width="content",
                    key=f"chat_{cid}",
                    on_click=open_chat,
                    args=(cid,),
                )
                del_col.button(
                    "",
                    icon=":material/delete:",
                    type="tertiary",
                    help="Delete this conversation",
                    key=f"del_{cid}",
                    on_click=delete_chat,
                    args=(cid,),
                )
    else:
        st.caption("No saved conversations yet.")

    # Compact knowledge base KPIs
    col_docs, col_chunks = st.columns(2, gap="small")
    col_docs.metric("PDFs", len(pdf_files), border=True, height="stretch")
    col_chunks.metric("Chunks", chunk_count, border=True, height="stretch")

    # PDF upload panel
    with st.container(border=True, gap="small"):
        st.markdown("**:material/upload_file: Add a document**")
        uploaded_file = st.file_uploader(
            "Upload a policy PDF",
            type=["pdf"],
            help="Text is extracted, chunked, embedded with MiniLM, and saved to ChromaDB.",
            label_visibility="collapsed",
        )
        index_clicked = st.button(
            "Index document",
            icon=":material/library_add:",
            type="primary",
            width="stretch",
            disabled=uploaded_file is None,
        )
        if index_clicked and uploaded_file is not None:
            safe_name = Path(uploaded_file.name).name
            save_path = DOCUMENTS_DIR / safe_name
            save_path.write_bytes(uploaded_file.getvalue())

            with st.spinner(f"Indexing {safe_name}..."):
                added_chunks = index_pdf(save_path)

            if added_chunks > 0:
                st.success(
                    f"Indexed {safe_name} ({added_chunks} chunks).",
                    title="Document ready",
                    icon=":material/check_circle:",
                )
                st.rerun()
            else:
                st.warning(
                    f"No selectable text was found in {safe_name}.",
                    title="Empty extraction",
                    icon=":material/warning:",
                )

    # List of PDFs currently in documents/
    st.markdown(f"**:material/folder_open: Indexed library ({len(pdf_files)})**")
    if pdf_files:
        with st.container(border=True, gap="xsmall"):
            for pdf_file in pdf_files:
                size_kb = pdf_file.stat().st_size / 1024
                name_col, del_col = st.columns(
                    [5, 1], vertical_alignment="center", gap="xsmall"
                )
                with name_col:
                    st.markdown(f":material/description: `{pdf_file.name}`")
                    st.caption(f"{size_kb:.0f} KB")
                del_col.button(
                    "",
                    icon=":material/delete:",
                    type="tertiary",
                    help=f"Delete {pdf_file.name}",
                    key=f"del_doc_{pdf_file.name}",
                    on_click=confirm_delete_document,
                    args=(pdf_file.name,),
                )
    else:
        st.caption("No PDF documents uploaded yet.")

    # Connected capabilities
    st.markdown("**:material/extension: Connected tools**")
    with st.container(horizontal=True, gap="xsmall"):
        st.badge("RAG", icon=":material/search:", color="blue")
        st.badge("Leave calc", icon=":material/calculate:", color="violet")
        st.badge("Company", icon=":material/apartment:", color="green")

    st.caption(f"LLM: `{short_model}`")
    st.caption(f"Embeddings: `{MODEL_NAME}`")

# --- Main area header ---
with st.container(horizontal=True, vertical_alignment="center"):
    st.title("DocuAgent AI", icon=":material/auto_awesome:")
    st.space("stretch")
    st.badge("Ready", icon=":material/check_circle:", color="green")

st.caption(
    "Ask questions about your uploaded PDFs, company details, or remaining leave balance."
)

# --- Chat input (with stop button during generation) ---
prompt = st.chat_input(
    "Ask about policies, company name, or leave balance...",
    submit_mode="stop",
)

stopped = bool(history) and history[-1]["role"] == "user"
retrying = not prompt and stopped and st.session_state.pop("retry_last", False)
if retrying:
    prompt = history[-1]["content"]

# --- Welcome screen shown before the first message ---
suggestions_slot = st.empty()
if not history and not prompt:
    with suggestions_slot.container(gap="medium"):
        with st.container(border=True, gap="small"):
            st.markdown("#### What can I help you look up?")
            st.caption(
                "DocuAgent AI combines semantic search over your PDFs with live MCP tools "
                "inside a LangChain/LangGraph agent loop."
            )
            card_cols = st.columns(3, gap="small")
            with card_cols[0].card(
                "Policy search", icon=":material/search:", caption="ChromaDB + MiniLM"
            ):
                st.caption("Grounded answers with exact source filenames.")
            with card_cols[1].card(
                "Leave calculator", icon=":material/calculate:", caption="MCP tool"
            ):
                st.caption("Looks up entitlement and subtracts days used.")
            with card_cols[2].card(
                "Company info", icon=":material/apartment:", caption="MCP tool"
            ):
                st.caption("Fetches organization details via stdio MCP.")

        st.markdown("**:material/tips_and_updates: Try asking**")
        picked = st.pills(
            "Suggested questions",
            list(SUGGESTIONS.keys()),
            label_visibility="collapsed",
            key=f"starter_suggestions_{open_id}",
        )
        if picked:
            prompt = SUGGESTIONS[picked]

if prompt:
    suggestions_slot.empty()

# --- Render existing conversation history ---
for msg in history:
    avatar = ":material/person:" if msg["role"] == "user" else ":material/smart_toy:"
    with st.chat_message(msg["role"], avatar=avatar):
        if msg["role"] == "assistant":
            render_tool_timeline(msg.get("tool_logs", []), msg.get("elapsed", 0.0))
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            render_answer_footer(
                msg.get("sources", []),
                msg.get("elapsed"),
                msg.get("tokens"),
                msg_id=msg.get("id"),
            )

# Offer retry when the previous run was stopped before completing
if not prompt and stopped:
    with st.chat_message("assistant", avatar=":material/smart_toy:"):
        st.caption("This response was interrupted before completing.")
        st.button(
            "Try again",
            icon=":material/refresh:",
            type="tertiary",
            on_click=queue_retry,
        )

# --- Handle a new or retried prompt ---
if prompt:
    if not retrying:
        history.append(
            {"id": uuid.uuid4().hex, "role": "user", "content": prompt}
        )
        # Persist only this chat merged with the latest file on disk
        st.session_state.chats = save_single_chat(open_id, history)
        with st.chat_message("user", avatar=":material/person:"):
            st.markdown(prompt)

    with st.chat_message("assistant", avatar=":material/smart_toy:"):
        error_text = None
        sources: list[str] = []
        tool_logs: list[dict] = []
        elapsed = 0.0
        tokens: int | None = None

        with st.status(":shimmer[Thinking]", type="compact") as status:
            try:
                answer, sources, tool_logs, elapsed, tokens = asyncio.run(
                    run_agent_async(history)
                )
                for log in tool_logs:
                    icon, title = TOOL_DISPLAY.get(
                        log["name"], (":material/build:", f"Ran {log['name']}")
                    )
                    with st.status(f"{icon} {title}", type="step", state="complete"):
                        if log["args"]:
                            st.caption("Arguments")
                            st.code(json.dumps(log["args"], indent=2), language="json")
                        if log["result"]:
                            st.caption("Output")
                            st.text(log["result"])
                status.update(
                    label=format_status_label(tool_logs, elapsed),
                    state="complete",
                )
            except Exception as err:
                error_text = str(err)
                answer = f"I ran into an error while processing your request: {err}"
                status.update(label="Request failed", state="error")

        if error_text:
            st.error(
                error_text,
                title="Agent error",
                icon=":material/error:",
            )
        else:
            st.markdown(answer)

        msg_id = uuid.uuid4().hex
        render_answer_footer(sources, elapsed if not error_text else None, tokens, msg_id)

    history.append(
        {
            "id": msg_id,
            "role": "assistant",
            "content": answer,
            "sources": sources,
            "tool_logs": tool_logs,
            "elapsed": elapsed,
            "tokens": tokens,
        }
    )
    st.session_state.chats = save_single_chat(open_id, history)
    st.rerun()
