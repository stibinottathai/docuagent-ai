import os
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

# 1. Load OpenRouter credentials from .env
load_dotenv()

api_key = os.getenv("OPENROUTER_API_KEY")
base_url = os.getenv("OPENROUTER_BASE_URL")
model = os.getenv("OPENROUTER_MODEL")

if not api_key or not base_url or not model:
    raise ValueError(
        "Missing OPENROUTER_API_KEY, OPENROUTER_BASE_URL, or OPENROUTER_MODEL in .env"
    )

# 2. Create the prompt template, LLM, and output parser
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are DocuAgent AI, a helpful and concise assistant."),
        ("user", "{question}"),
    ]
)

llm = ChatOpenAI(
    model=model,
    api_key=api_key,
    base_url=base_url,
)

parser = StrOutputParser()

# 3. Connect them into a chain using LCEL (pipe operator)
chain = prompt | llm | parser

# 4. Accept a question from the terminal
question = input("Ask a question: ").strip()
if not question:
    print("Please enter a non-empty question.")
    raise SystemExit(1)

# 5. Run the chain and print the answer
answer = chain.invoke({"question": question})
print("\nAI Answer:")
print(answer)
