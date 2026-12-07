"""Interactive Q&A (RAG agent) over a saved recon index.

Usage:
    python src/ask.py                      # uses the newest index
    python src/ask.py --index output/indexes/bradley_edu_...  "Who maintains the faculty handbook?"
Type 'reset' to clear conversation memory, 'quit' to exit.
"""

from __future__ import annotations

import argparse
import sys

from osint.rag import RagError, ReconQA, list_indexes


def main(argv: list[str] | None = None) -> int:
    # Windows consoles default to cp1252; LLM answers often contain characters like U+2011.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="Ask questions about a completed recon run")
    ap.add_argument("question", nargs="?", help="Ask one question and exit (omit for interactive mode)")
    ap.add_argument("--index", help="Index folder (default: newest under output/indexes)")
    args = ap.parse_args(argv)

    index = args.index
    if not index:
        found = list_indexes()
        if not found:
            print("No indexes yet - run src/main.py first.")
            return 1
        index = found[0]["path"]
    try:
        qa = ReconQA(index)
    except RagError as e:
        print(e)
        return 1
    print(f"Loaded index for {qa.meta.get('target', {}).get('name')} ({qa.meta.get('chunks')} chunks)")

    def ask(q: str) -> None:
        try:
            r = qa.ask(q)
        except RagError as e:
            print(f"Error: {e}")
            return
        for c in r["tool_calls"]:
            print(f"  -> {c['tool']}({c['query']!r})")
        print("\n" + r["answer"] + "\n")

    if args.question:
        ask(args.question)
        return 0
    suggested = qa.meta.get("suggested_questions") or []
    if suggested:
        print("Suggested questions (type the number):")
        for n, sq in enumerate(suggested, 1):
            print(f"  {n}. {sq}")
    while True:
        try:
            q = input("question> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in {"quit", "exit"}:
            break
        if q.lower() == "reset":
            qa.reset()
            print("(conversation memory cleared)")
            continue
        if q.isdigit() and 1 <= int(q) <= len(suggested):
            q = suggested[int(q) - 1]
            print(q)
        if q:
            ask(q)
    return 0


if __name__ == "__main__":
    sys.exit(main())
