import logging
import os
import re
import sys
import time
from functools import lru_cache
from pathlib import Path
from threading import Lock

import chromadb
from dotenv import load_dotenv
from langchain.agents import create_agent
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_openai import ChatOpenAI


CHROMA_DB_PATH = "chroma_db"
COLLECTION_NAME = "company_documents"
MCP_SERVER_PATH = str(Path(__file__).with_name("mcp_server.py").resolve())
TOP_K = 3
RECURSION_LIMIT = 15

load_dotenv()


def get_llm_config() -> tuple[str, str, str]:
    api_key = os.getenv("OPENROUTER_API_KEY")
    base_url = os.getenv("OPENROUTER_BASE_URL")
    model = os.getenv("OPENROUTER_MODEL")
    if not api_key or not base_url or not model:
        raise ValueError(
            "Missing OPENROUTER_API_KEY, OPENROUTER_BASE_URL, or OPENROUTER_MODEL."
        )
    return api_key, base_url, model


@lru_cache(maxsize=1)
def get_collection():
    client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
    return client.get_collection(name=COLLECTION_NAME, embedding_function=None)


def get_collection_count() -> int:
    return get_collection().count()


# Chroma's ONNX version of the same all-MiniLM-L6-v2 model used by Streamlit.
@lru_cache(maxsize=1)
def get_embeddings():
    return DefaultEmbeddingFunction()


def format_tool_result(content) -> str:
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    return str(content)


logger = logging.getLogger("uvicorn.error")
_search_lock = Lock()


def keyword_search(query: str):
    """Rank matching chunks when the local embedding runtime is unavailable."""
    terms = set(re.findall(r"\w+", query.casefold())) - {
        "the", "is", "a", "an", "of", "to", "what", "how", "are", "in", "for", "and"
    }
    collection = get_collection()
    matches = []
    for offset in range(0, collection.count(), 100):
        page = collection.get(limit=100, offset=offset, include=["documents", "metadatas"])
        for content, metadata in zip(page["documents"], page["metadatas"]):
            words = re.findall(r"\w+", content.casefold())
            score = (len(terms.intersection(words)), sum(w in terms for w in words))
            if score[0]:
                matches.append((score, content, metadata))
    matches.sort(key=lambda item: item[0], reverse=True)
    return [(content, metadata) for _, content, metadata in matches[:TOP_K]]


def retrieve(query: str):
    with _search_lock:
        stage = "embedding"
        try:
            vector = get_embeddings()([query])[0].tolist()
            stage = "vector query"
            results = get_collection().query(query_embeddings=[vector], n_results=TOP_K)
            return list(zip(results["documents"][0], results["metadatas"][0]))
        except Exception as exc:
            logger.warning("Search failed at %s (%s), using keyword search",
                           stage, type(exc).__name__)
            return keyword_search(query)


def build_rag_tool():
    @tool
    def search_documents(query: str) -> str:
        """Search uploaded company policy PDFs and return relevant excerpts with source filenames."""
        parts = []
        for content, metadata in retrieve(query):
            filename = (metadata or {}).get("filename", "unknown")
            parts.append(f"[Source: {filename}]\n{content}")
        if not parts:
            return "No relevant documents found."
        return "\n\n".join(parts)

    return search_documents


async def ask_agent(messages: list[dict]) -> dict:
    """Run the RAG + MCP LangChain/LangGraph agent and return answer + metadata."""
    api_key, base_url, model = get_llm_config()
    start_time = time.perf_counter()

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

    tools = [build_rag_tool(), *mcp_tools]
    llm = ChatOpenAI(model=model, api_key=api_key, base_url=base_url)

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
        {"role": msg["role"], "content": msg["content"]} for msg in messages
    ]

    result = await agent.ainvoke(
        {"messages": input_messages},
        config={"recursion_limit": RECURSION_LIMIT},
    )

    elapsed = time.perf_counter() - start_time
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
            log_entry = {"name": call["name"], "args": call["args"], "result": ""}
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

    return {
        "answer": result["messages"][-1].content,
        "sources": sorted(sources),
        "tool_logs": tool_logs,
        "elapsed": round(elapsed, 2),
        "tokens": total_tokens if found_tokens else None,
    }
