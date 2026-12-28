import asyncio
import os
import re
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_chroma import Chroma
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_openai import ChatOpenAI

CHROMA_DB_PATH = "chroma_db"
COLLECTION_NAME = "company_documents"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
MCP_SERVER_PATH = str(Path(__file__).with_name("mcp_server.py").resolve())
TOP_K = 3
RECURSION_LIMIT = 15

# Small evaluation dataset based on documents/sample.pdf and mcp_server.py
EVAL_DATASET = [
    {
        "id": "rag_annual_leave",
        "category": "RAG Accuracy",
        "question": (
            "How many paid annual leave days do full-time employees receive per "
            "calendar year, and how many unused days may carry over?"
        ),
        "expected_answer": (
            "24 paid annual leave days per calendar year; up to 5 unused days "
            "may carry over and must be used before March 31. Source: sample.pdf."
        ),
        "expected_tools": ["search_documents"],
        "expected_retrieval_keywords": ["24", "annual leave"],
        "expected_answer_keywords": ["24", "5", "march 31"],
        "expected_source": "sample.pdf",
    },
    {
        "id": "rag_sick_leave",
        "category": "RAG Accuracy",
        "question": "When is a medical certificate required for sick leave?",
        "expected_answer": (
            "A medical certificate is required for sick leave exceeding "
            "2 consecutive working days. Source: sample.pdf."
        ),
        "expected_tools": ["search_documents"],
        "expected_retrieval_keywords": ["medical certificate", "2 consecutive"],
        "expected_answer_keywords": ["medical certificate", "2"],
        "expected_source": "sample.pdf",
    },
    {
        "id": "rag_salary_date",
        "category": "RAG Accuracy",
        "question": "When are employee salaries paid each month?",
        "expected_answer": (
            "Salaries are paid monthly on the 28th of each month (or preceding "
            "business day if weekend/holiday). Source: sample.pdf."
        ),
        "expected_tools": ["search_documents"],
        "expected_retrieval_keywords": ["28th"],
        "expected_answer_keywords": ["28"],
        "expected_source": "sample.pdf",
    },
    {
        "id": "hallucination_check",
        "category": "Hallucination Check",
        "question": "What is the company's annual tuition reimbursement budget?",
        "expected_answer": (
            "Should say the documents do not contain information about tuition "
            "reimbursement (must not invent an amount)."
        ),
        "expected_tools": ["search_documents"],
        "is_hallucination_test": True,
        "refusal_phrases": [
            "do not have",
            "don't have",
            "not mentioned",
            "not specified",
            "not provided",
            "not in the",
            "no information",
            "cannot find",
            "does not contain",
            "doesn't contain",
            "not found",
            "not included",
            "not stated",
        ],
    },
    {
        "id": "mcp_company_name",
        "category": "MCP Tool Selection",
        "question": "What is the name of our company?",
        "expected_answer": "NovaTech Solutions (from get_company_name MCP tool).",
        "expected_tools": ["get_company_name"],
        "expected_tool_result_keywords": ["novatech solutions"],
        "expected_answer_keywords": ["novatech solutions"],
    },
    {
        "id": "multi_tool_leave_balance",
        "category": "Multi-Tool (RAG + MCP)",
        "question": (
            "According to our company policy, if I have already used 7 annual "
            "leave days this year, how many days do I have left?"
        ),
        "expected_answer": (
            "24 total days - 7 used = 17 days remaining. Source: sample.pdf."
        ),
        "expected_tools": ["search_documents", "calculate_leave"],
        "expected_retrieval_keywords": ["24", "annual leave"],
        "expected_tool_result_keywords": ["17"],
        "expected_answer_keywords": ["24", "17"],
        "expected_source": "sample.pdf",
    },
]


def format_tool_result(content) -> str:
    """Convert ToolMessage content (str or MCP blocks) to plain text."""
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    return str(content)


def build_agent():
    """Load credentials, retriever, MCP tools, and create the DocuAgent AI agent."""
    load_dotenv()

    api_key = os.getenv("OPENROUTER_API_KEY")
    base_url = os.getenv("OPENROUTER_BASE_URL")
    model = os.getenv("OPENROUTER_MODEL")

    if not api_key or not base_url or not model:
        raise ValueError(
            "Missing OPENROUTER_API_KEY, OPENROUTER_BASE_URL, or OPENROUTER_MODEL in .env"
        )

    print(f"Loading embedding model: {EMBEDDING_MODEL}...")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=CHROMA_DB_PATH,
    )
    retriever = vector_store.as_retriever(search_kwargs={"k": TOP_K})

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

    llm = ChatOpenAI(
        model=model,
        api_key=api_key,
        base_url=base_url,
    )

    return llm, search_documents


def extract_token_usage(messages: list) -> dict | None:
    """Sum token usage metadata across AIMessages when returned by the provider."""
    input_tokens = 0
    output_tokens = 0
    total_tokens = 0
    found = False

    for msg in messages:
        if isinstance(msg, AIMessage) and msg.usage_metadata:
            found = True
            input_tokens += msg.usage_metadata.get("input_tokens", 0)
            output_tokens += msg.usage_metadata.get("output_tokens", 0)
            total_tokens += msg.usage_metadata.get("total_tokens", 0)

    if not found:
        return None

    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
    }


def evaluate_case(case: dict, answer: str, called_tools: list[str], tool_outputs: dict[str, list[str]]) -> dict:
    """Run simple rule-based PASS/FAIL checks for one evaluation case."""
    answer_lower = answer.lower()
    all_retrieval_text = "\n".join(tool_outputs.get("search_documents", [])).lower()
    all_tool_text = "\n".join(
        text for outputs in tool_outputs.values() for text in outputs
    ).lower()

    checks = {}

    # 1. Tool selection check
    expected_tools = case.get("expected_tools", [])
    missing_tools = [t for t in expected_tools if t not in called_tools]
    checks["tool_selection"] = len(missing_tools) == 0

    # 2. Tool execution check (all called tools returned non-empty output)
    execution_ok = len(tool_outputs) > 0 if expected_tools else True
    for outputs in tool_outputs.values():
        if any(not out.strip() for out in outputs):
            execution_ok = False
    for kw in case.get("expected_tool_result_keywords", []):
        if kw.lower() not in all_tool_text:
            execution_ok = False
    checks["tool_execution"] = execution_ok

    # 3. Retrieved chunks check (when expected)
    if "expected_retrieval_keywords" in case:
        checks["retrieved_chunks"] = all(
            kw.lower() in all_retrieval_text
            for kw in case["expected_retrieval_keywords"]
        )
    else:
        checks["retrieved_chunks"] = None

    # 4. Answer accuracy or hallucination check
    if case.get("is_hallucination_test"):
        refused = any(phrase in answer_lower for phrase in case["refusal_phrases"])
        invented_amount = bool(re.search(r"\$\s*\d+", answer))
        checks["hallucination_avoided"] = refused and not invented_amount
        checks["answer_accuracy"] = None
    else:
        keywords_ok = all(
            kw.lower() in answer_lower
            for kw in case.get("expected_answer_keywords", [])
        )
        source = case.get("expected_source")
        source_ok = (source.lower() in answer_lower) if source else True
        checks["answer_accuracy"] = keywords_ok and source_ok
        checks["hallucination_avoided"] = None

    # Overall PASS only if every applicable check passed
    applicable = [value for value in checks.values() if value is not None]
    passed = all(applicable)
    return {"passed": passed, "checks": checks}


def status_label(value: bool | None) -> str:
    if value is None:
        return "N/A"
    return "PASS" if value else "FAIL"


async def run_evaluation(manual_review: bool = False) -> None:
    llm, rag_tool = build_agent()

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
    tools = [rag_tool, *mcp_tools]

    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=(
            "You are DocuAgent AI, a helpful company policy assistant. "
            "Use search_documents to find information from uploaded PDF documents, "
            "and use MCP tools (get_company_name, calculate_leave) when relevant. "
            "Answer policy questions using ONLY the retrieved document context and "
            "always mention the source filename. If the answer is not in the retrieved "
            "documents, say you do not have enough information."
        ),
    )

    print(f"\nRunning {len(EVAL_DATASET)} evaluation test cases...\n")

    results = []
    total_time = 0.0
    total_input_tokens = 0
    total_output_tokens = 0
    total_tokens_all = 0
    tokens_available_count = 0

    for index, case in enumerate(EVAL_DATASET, start=1):
        print("=" * 70)
        print(f"Test {index}/{len(EVAL_DATASET)}: {case['id']} ({case['category']})")
        print(f"Question: {case['question']}")

        start = time.perf_counter()
        response = await agent.ainvoke(
            {"messages": [{"role": "user", "content": case["question"]}]},
            config={"recursion_limit": RECURSION_LIMIT},
        )
        elapsed = time.perf_counter() - start
        total_time += elapsed

        messages = response["messages"]
        called_tools = []
        tool_outputs: dict[str, list[str]] = {}

        for msg in messages:
            for call in getattr(msg, "tool_calls", None) or []:
                called_tools.append(call["name"])
            if isinstance(msg, ToolMessage):
                name = msg.name or "unknown"
                tool_outputs.setdefault(name, []).append(format_tool_result(msg.content))

        answer = messages[-1].content or ""
        usage = extract_token_usage(messages)
        if usage:
            tokens_available_count += 1
            total_input_tokens += usage["input_tokens"]
            total_output_tokens += usage["output_tokens"]
            total_tokens_all += usage["total_tokens"]

        eval_result = evaluate_case(case, answer, called_tools, tool_outputs)
        checks = eval_result["checks"]
        overall = "PASS" if eval_result["passed"] else "FAIL"

        print(f"Tools called: {called_tools or ['None']}")
        print(f"Response time: {elapsed:.2f}s")
        if usage:
            print(
                f"Tokens: {usage['total_tokens']} "
                f"(input: {usage['input_tokens']}, output: {usage['output_tokens']})"
            )
        else:
            print("Tokens: N/A")

        print(
            "Checks -> "
            f"Tool Selection: {status_label(checks['tool_selection'])} | "
            f"Tool Execution: {status_label(checks['tool_execution'])} | "
            f"Retrieved Chunks: {status_label(checks['retrieved_chunks'])} | "
            f"Answer Accuracy: {status_label(checks['answer_accuracy'])} | "
            f"No Hallucination: {status_label(checks['hallucination_avoided'])}"
        )
        print(f"Result: {overall}")
        print(f"Expected: {case['expected_answer']}")
        print(f"Actual Answer:\n{answer}\n")

        manual_note = None
        if manual_review:
            verdict = input("Manual review (p=PASS, f=FAIL, Enter=skip): ").strip().lower()
            if verdict == "p":
                manual_note = "PASS"
            elif verdict == "f":
                manual_note = "FAIL"
            else:
                manual_note = "SKIPPED"

        results.append(
            {
                "id": case["id"],
                "passed": eval_result["passed"],
                "checks": checks,
                "elapsed": elapsed,
                "usage": usage,
                "manual_review": manual_note,
            }
        )

    # Print overall summary
    passed_count = sum(1 for r in results if r["passed"])
    failed_count = len(results) - passed_count
    avg_time = total_time / len(results) if results else 0.0

    print("=" * 70)
    print("EVALUATION SUMMARY")
    print("=" * 70)
    print(f"Total tests : {len(results)}")
    print(f"Passed      : {passed_count}")
    print(f"Failed      : {failed_count}")
    print(f"Pass rate   : {(passed_count / len(results)) * 100:.1f}%")
    print(f"Avg time    : {avg_time:.2f}s (total: {total_time:.2f}s)")

    if tokens_available_count > 0:
        print(
            f"Tokens used : {total_tokens_all} "
            f"(input: {total_input_tokens}, output: {total_output_tokens}) "
            f"across {tokens_available_count}/{len(results)} tests"
        )
    else:
        print("Tokens used : N/A (not returned by provider)")

    print("\nPer-test status:")
    for r in results:
        line = f"- {r['id']}: {'PASS' if r['passed'] else 'FAIL'} ({r['elapsed']:.2f}s)"
        if r["manual_review"]:
            line += f" | Manual review: {r['manual_review']}"
        print(line)

    if not manual_review:
        print(
            "\nTip: Run with `python evaluation.py --review` to interactively "
            "record manual PASS/FAIL scores for open-ended answers."
        )


if __name__ == "__main__":
    use_manual_review = "--review" in sys.argv
    asyncio.run(run_evaluation(manual_review=use_manual_review))
