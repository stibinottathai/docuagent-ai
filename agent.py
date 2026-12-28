import json
import os
from dotenv import load_dotenv
from openai import OpenAI

from semantic_search import search_documents as chroma_search

MAX_ITERATIONS = 5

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


# 2. Define the tools available to the agent
def search_documents(query: str) -> list[dict]:
    """Search the company documents in ChromaDB and return top matches."""
    matches = chroma_search(query, top_k=3)
    return [
        {
            "filename": match["metadata"].get("filename", "unknown"),
            "text": match["text"],
        }
        for match in matches
    ]


def calculate_leave(total: float, used: float) -> float:
    """Calculate remaining leave days."""
    return total - used


# 3. Describe the tools using JSON schemas so the LLM knows how to use them
tools = [
    {
        "type": "function",
        "function": {
            "name": "search_documents",
            "description": (
                "Search company policy documents (annual leave, sick leave, working hours, "
                "salary, overtime, etc.) and return relevant text chunks with filenames."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query describing what policy info to find.",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_leave",
            "description": "Calculate remaining leave days by subtracting used days from total days.",
            "parameters": {
                "type": "object",
                "properties": {
                    "total": {
                        "type": "number",
                        "description": "Total leave days available.",
                    },
                    "used": {
                        "type": "number",
                        "description": "Number of leave days already used.",
                    },
                },
                "required": ["total", "used"],
            },
        },
    },
]

# 4. Accept a question from the user
question = input("Ask DocuAgent AI: ").strip()
if not question:
    print("Please enter a non-empty question.")
    raise SystemExit(1)

messages = [
    {
        "role": "system",
        "content": (
            "You are DocuAgent AI, a helpful company policy assistant. "
            "Use search_documents to find policy details and calculate_leave to compute "
            "remaining leave days. Only answer using tool results for company policies, "
            "and mention the source filename when citing document information."
        ),
    },
    {"role": "user", "content": question},
]

# 5. Simple agent loop (up to MAX_ITERATIONS)
for iteration in range(1, MAX_ITERATIONS + 1):
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        tools=tools,
    )

    assistant_message = response.choices[0].message

    # If the LLM did not request any tool calls, we have the final answer
    if not assistant_message.tool_calls:
        print("\nFinal AI Answer:")
        print(assistant_message.content)
        break

    messages.append(assistant_message)

    for tool_call in assistant_message.tool_calls:
        tool_name = tool_call.function.name
        arguments = json.loads(tool_call.function.arguments)

        print(f"\n[Iteration {iteration}] Tool call: {tool_name}")
        print(f"Arguments: {arguments}")

        if tool_name == "search_documents":
            result = search_documents(query=arguments["query"])
        elif tool_name == "calculate_leave":
            result = {"remaining_leave": calculate_leave(
                total=arguments["total"],
                used=arguments["used"],
            )}
        else:
            result = {"error": f"Unknown tool: {tool_name}"}

        print(f"Result: {result}")

        messages.append(
            {
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": json.dumps(result),
            }
        )
else:
    print(f"\nStopped after reaching the maximum of {MAX_ITERATIONS} iterations without a final answer.")
