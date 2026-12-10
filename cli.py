"""Command-line interface for the RAG-Based CV Analysis AI Agent."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from dotenv import load_dotenv

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cv_agent import CVAgentConfig, CVAnalysisAgent, CVVectorStore, process_cv


def main() -> None:
    load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env", override=True)

    parser = argparse.ArgumentParser(
        description="RAG-Based AI Agent for CV Analysis (LangChain + Groq + FAISS)"
    )
    parser.add_argument(
        "--cv",
        required=True,
        help="Path to a PDF or DOCX CV file.",
    )
    parser.add_argument(
        "--question",
        "-q",
        default=None,
        help="Single question to ask. If omitted, starts an interactive session.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Optional Groq model override (default from config/.env).",
    )
    parser.add_argument(
        "--save-index",
        default=None,
        help="Optional directory path to save the built FAISS index.",
    )
    args = parser.parse_args()

    config = CVAgentConfig(groq_model=args.model) if args.model else CVAgentConfig()
    cv_path = Path(args.cv)

    print(f"Processing CV: {cv_path} ...")
    processed = process_cv(cv_path, config=config)
    print(
        f"Extracted {len(processed.chunks)} chunks across sections: "
        f"{', '.join(processed.sections.keys())}"
    )

    cv_store = CVVectorStore.from_processed_cv(processed, config=config)
    if args.save_index:
        saved_dir = cv_store.save_local(args.save_index)
        print(f"Saved FAISS index to: {saved_dir}")

    agent = CVAnalysisAgent(cv_store=cv_store, config=config)

    if args.question:
        response = agent.ask(args.question)
        _print_response(response)
        return

    print("\nInteractive CV Q&A started. Type 'exit' or 'quit' to stop.\n")
    history: list[tuple[str, str]] = []
    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break
        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            break

        response = agent.ask(question, chat_history=history)
        _print_response(response)
        history.append((question, response.answer))


def _print_response(response) -> None:
    if response.tool_calls:
        tools_used = ", ".join(
            f"{t.tool_name}({t.arguments})" for t in response.tool_calls
        )
        print(f"\n[Tools Used]: {tools_used}")
    print(f"\nAssistant:\n{response.answer}\n")


if __name__ == "__main__":
    main()
