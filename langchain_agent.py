import os
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_chroma import Chroma
from langchain_core.tools import tool
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI

CHROMA_DB_PATH = "chroma_db"
COLLECTION_NAME = "company_documents"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
TOP_K = 3
RECURSION_LIMIT = 15

# 1. Load OpenRouter credentials from .env
load_dotenv()

api_key = os.getenv("OPENROUTER_API_KEY")
base_url = os.getenv("OPENROUTER_BASE_URL")
model = os.getenv("OPENROUTER_MODEL")

if not api_key or not base_url or not model:
    raise ValueError(
        "Missing OPENROUTER_API_KEY, OPENROUTER_BASE_URL, or OPENROUTER_MODEL in .env"
    )

# 2. Reuse our existing MiniLM embeddings and ChromaDB collection as a retriever
print(f"Loading embedding model: {EMBEDDING_MODEL}...")
embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

vector_store = Chroma(
    collection_name=COLLECTION_NAME,
    embedding_function=embeddings,
    persist_directory=CHROMA_DB_PATH,
)

retriever = vector_store.as_retriever(search_kwargs={"k": TOP_K})


# 3. Define tools using LangChain's @tool decorator
@tool
def search_documents(query: str) -> str:
    """Search company policy documents (annual leave, sick leave, working hours, salary, overtime) and return relevant excerpts with source filenames."""
    docs = retriever.invoke(query)
    if not docs:
        return "No relevant documents found."

    parts = []
    for doc in docs:
        filename = doc.metadata.get("filename", "unknown")
        parts.append(f"[Source: {filename}]\n{doc.page_content}")
    return "\n\n".join(parts)


@tool
def calculate_leave(total: float, used: float) -> float:
    """Calculate remaining leave days by subtracting used days from total days."""
    return total - used


# 4. Configure the DeepSeek LLM via OpenRouter and build the agent
llm = ChatOpenAI(
    model=model,
    api_key=api_key,
    base_url=base_url,
)

agent = create_agent(
    model=llm,
    tools=[search_documents, calculate_leave],
    system_prompt=(
        "You are DocuAgent AI, a helpful company policy assistant. "
        "Use search_documents to look up company policies and calculate_leave "
        "to calculate remaining leave days. Only answer policy questions using "
        "tool results, and mention the source filename."
    ),
)

# 5. Accept a question from the terminal and run the agent
question = input("Ask DocuAgent AI: ").strip()
if not question:
    print("Please enter a non-empty question.")
    raise SystemExit(1)

result = agent.invoke(
    {"messages": [{"role": "user", "content": question}]},
    config={"recursion_limit": RECURSION_LIMIT},
)

# 6. Print all tool calls and the final AI answer
print("\nTool Calls:")
found_tool_call = False
for message in result["messages"]:
    tool_calls = getattr(message, "tool_calls", None)
    if tool_calls:
        found_tool_call = True
        for tool_call in tool_calls:
            print(f"- {tool_call['name']}({tool_call['args']})")

if not found_tool_call:
    print("- None")

print("\nFinal AI Answer:")
print(result["messages"][-1].content)
