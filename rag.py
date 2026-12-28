import os
from dotenv import load_dotenv
from openai import OpenAI

from semantic_search import search_documents

# 1. Load OpenRouter credentials from .env
load_dotenv()

api_key = os.getenv("OPENROUTER_API_KEY")
base_url = os.getenv("OPENROUTER_BASE_URL")
model = os.getenv("OPENROUTER_MODEL")

if not api_key or not base_url or not model:
    raise ValueError(
        "Missing OPENROUTER_API_KEY, OPENROUTER_BASE_URL, or OPENROUTER_MODEL in .env"
    )

client = OpenAI(api_key=api_key, base_url=base_url)

# 2. Accept a question from the user
question = input("Ask a question about company documents: ").strip()
if not question:
    print("Please enter a non-empty question.")
    raise SystemExit(1)

# 3. Retrieve the top 3 relevant chunks using semantic search
matches = search_documents(question, top_k=3)

# 4. Combine the retrieved chunks and their filenames into a single context
context_parts = []
for match in matches:
    filename = match["metadata"].get("filename", "unknown")
    context_parts.append(f"[Source: {filename}]\n{match['text']}")

context = "\n\n".join(context_parts)

# 5. Send the context and question to DeepSeek via OpenRouter
response = client.chat.completions.create(
    model=model,
    messages=[
        {
            "role": "system",
            "content": (
                "You are DocuAgent AI. Answer the user's question using ONLY "
                "the provided context. Always mention the source filename in your "
                "answer. If the answer is not in the context, say you do not have "
                "enough information in the provided documents."
            ),
        },
        {
            "role": "user",
            "content": f"Context:\n{context}\n\nQuestion: {question}",
        },
    ],
)

# 6. Print the answer
print("\nAI Answer:")
print(response.choices[0].message.content)
