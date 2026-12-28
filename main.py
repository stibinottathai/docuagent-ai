import os
from dotenv import load_dotenv
from openai import OpenAI

# Load environment variables from the .env file
load_dotenv()

api_key = os.getenv("OPENROUTER_API_KEY")
base_url = os.getenv("OPENROUTER_BASE_URL")
model = os.getenv("OPENROUTER_MODEL")

if not api_key or not base_url or not model:
    raise ValueError(
        "Missing OPENROUTER_API_KEY, OPENROUTER_BASE_URL, or OPENROUTER_MODEL in .env"
    )

# Initialize the OpenAI client configured for OpenRouter
client = OpenAI(
    api_key=api_key,
    base_url=base_url,
)

# Store conversation history starting with a system prompt
messages = [
    {
        "role": "system",
        "content": "You are DocuAgent AI, a helpful and concise assistant.",
    }
]

print("DocuAgent AI Chatbot (type 'exit' to quit)")

while True:
    question = input("\nYou: ").strip()

    if question.lower() == "exit":
        print("Goodbye!")
        break

    if not question:
        continue

    # Add the user's question to the conversation history
    messages.append({"role": "user", "content": question})

    response = client.chat.completions.create(
        model=model,
        messages=messages,
    )

    answer = response.choices[0].message.content

    # Add the AI's reply to the conversation history
    messages.append({"role": "assistant", "content": answer})

    print("\nAI:", answer)
