import asyncio
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.messages import ToolMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_openai import ChatOpenAI

RECURSION_LIMIT = 15
SERVER_PATH = str(Path(__file__).with_name("mcp_server.py").resolve())


async def main() -> None:
    # 1. Load OpenRouter credentials from .env
    load_dotenv()

    api_key = os.getenv("OPENROUTER_API_KEY")
    base_url = os.getenv("OPENROUTER_BASE_URL")
    model = os.getenv("OPENROUTER_MODEL")

    if not api_key or not base_url or not model:
        raise ValueError(
            "Missing OPENROUTER_API_KEY, OPENROUTER_BASE_URL, or OPENROUTER_MODEL in .env"
        )

    # 2. Connect to our local MCP server using stdio transport
    mcp_client = MultiServerMCPClient(
        {
            "docuagent": {
                "command": sys.executable,
                "args": [SERVER_PATH],
                "transport": "stdio",
            }
        }
    )

    # 3. Discover tools exposed by the MCP server
    tools = await mcp_client.get_tools()

    print("Discovered MCP Tools:")
    for tool in tools:
        print(f"- {tool.name}: {tool.description}")

    # 4. Create the DeepSeek LLM and LangChain agent with the MCP tools
    llm = ChatOpenAI(
        model=model,
        api_key=api_key,
        base_url=base_url,
    )

    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=(
            "You are DocuAgent AI, a helpful assistant. "
            "Use the available MCP tools when answering questions about the company name "
            "or leave calculations."
        ),
    )

    # 5. Accept a question from the terminal
    question = input("\nAsk DocuAgent AI (MCP Agent): ").strip()
    if not question:
        print("Please enter a non-empty question.")
        raise SystemExit(1)

    # 6. Run the agent asynchronously (MCP tools execute asynchronously)
    result = await agent.ainvoke(
        {"messages": [{"role": "user", "content": question}]},
        config={"recursion_limit": RECURSION_LIMIT},
    )

    # 7. Print tool calls, tool execution results, and the final AI answer
    print("\nTool Execution:")
    found_tool_call = False
    for message in result["messages"]:
        tool_calls = getattr(message, "tool_calls", None)
        if tool_calls:
            found_tool_call = True
            for tool_call in tool_calls:
                print(f"- Call: {tool_call['name']}({tool_call['args']})")
        if isinstance(message, ToolMessage):
            print(f"  Result ({message.name}): {message.content}")

    if not found_tool_call:
        print("- None")

    print("\nFinal AI Answer:")
    print(result["messages"][-1].content)


if __name__ == "__main__":
    asyncio.run(main())
