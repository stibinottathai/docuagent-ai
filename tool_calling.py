import json
import os
from dotenv import load_dotenv
from openai import OpenAI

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


# 2. Define the Python function (tool)
def calculate_leave(total: float, used: float) -> float:
    """Calculate remaining leave days."""
    return total - used


# 3. Describe the tool so the LLM knows when and how to call it
tools = [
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
    }
]

# 4. Accept a question from the user
question = input("Ask a leave calculation question: ").strip()
if not question:
    print("Please enter a non-empty question.")
    raise SystemExit(1)

messages = [
    {
        "role": "system",
        "content": (
            "You are DocuAgent AI, a helpful assistant. "
            "Use the calculate_leave tool whenever the user asks about remaining leave days."
        ),
    },
    {"role": "user", "content": question},
]

# 5. Send the question and tool definitions to DeepSeek
first_response = client.chat.completions.create(
    model=model,
    messages=messages,
    tools=tools,
)

assistant_message = first_response.choices[0].message

# 6. Check if the LLM requested a tool call
if assistant_message.tool_calls:
    messages.append(assistant_message)

    for tool_call in assistant_message.tool_calls:
        tool_name = tool_call.function.name
        arguments = json.loads(tool_call.function.arguments)

        print(f"\nSelected tool: {tool_name}")
        print(f"Arguments: {arguments}")

        if tool_name == "calculate_leave":
            result = calculate_leave(
                total=arguments["total"],
                used=arguments["used"],
            )
            print(f"Function result: {result}")

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": json.dumps({"remaining_leave": result}),
                }
            )
        else:
            print(f"Unknown tool requested: {tool_name}")
            raise SystemExit(1)

    # 7. Send the tool result back to DeepSeek for the final answer
    final_response = client.chat.completions.create(
        model=model,
        messages=messages,
    )

    print("\nFinal AI Response:")
    print(final_response.choices[0].message.content)
else:
    print("\nNo tool was selected.")
    print("\nFinal AI Response:")
    print(assistant_message.content)
