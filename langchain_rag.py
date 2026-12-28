import os
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI

CHROMA_DB_PATH = "chroma_db"
COLLECTION_NAME = "company_documents"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
TOP_K = 3

# 1. Load OpenRouter credentials from .env
load_dotenv()

api_key = os.getenv("OPENROUTER_API_KEY")
base_url = os.getenv("OPENROUTER_BASE_URL")
model = os.getenv("OPENROUTER_MODEL")

if not api_key or not base_url or not model:
    raise ValueError(
        "Missing OPENROUTER_API_KEY, OPENROUTER_BASE_URL, or OPENROUTER_MODEL in .env"
    )

# 2. Load the existing embedding model and ChromaDB collection
print(f"Loading embedding model: {EMBEDDING_MODEL}...")
embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

vector_store = Chroma(
    collection_name=COLLECTION_NAME,
    embedding_function=embeddings,
    persist_directory=CHROMA_DB_PATH,
)

# 3. Create a LangChain retriever that returns the top 3 matching chunks
retriever = vector_store.as_retriever(search_kwargs={"k": TOP_K})

# 4. Ask the user for a question
question = input("Ask a question about company documents: ").strip()
if not question:
    print("Please enter a non-empty question.")
    raise SystemExit(1)

# 5. Retrieve relevant chunks and print them
docs = retriever.invoke(question)

print(f"\nRetrieved {len(docs)} chunks:\n")
context_parts = []
for rank, doc in enumerate(docs, start=1):
    filename = doc.metadata.get("filename", "unknown")
    print(f"--- Chunk {rank} (Source: {filename}) ---")
    print(doc.page_content)
    print()
    context_parts.append(f"[Source: {filename}]\n{doc.page_content}")

context = "\n\n".join(context_parts)

# 6. Build the PromptTemplate, ChatOpenAI LLM, and StrOutputParser chain
prompt = PromptTemplate.from_template(
    """You are DocuAgent AI. Answer the user's question using ONLY the provided context.
Always mention the source filename in your answer.
If the answer is not in the context, say you do not have enough information in the provided documents.

Context:
{context}

Question: {question}

Answer:"""
)

llm = ChatOpenAI(
    model=model,
    api_key=api_key,
    base_url=base_url,
)

parser = StrOutputParser()

chain = prompt | llm | parser

# 7. Generate and print the final AI answer
answer = chain.invoke({"context": context, "question": question})
print("Final AI Answer:")
print(answer)
