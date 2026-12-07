"""Retrieval evaluation for a saved RAG index (no LLM calls).

    python src/eval_rag.py                                  # newest index, eval/bradley_rag.json, all modes
    python src/eval_rag.py --index output/indexes/<name> --set eval/bradley_rag.json -k 4 --mode hybrid

Each question has a `gold` regex; a retrieved chunk is relevant when it matches. Reports, per
retrieval mode (dense / bm25 / hybrid / rerank): recall@k (a relevant chunk is in the top k), MRR@k, and
the share of top-k slots taken by table-of-contents chunks (keyword-dense, answer-free noise).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from osint.rag import _bm25, is_toc_chunk, list_indexes, retrieve  # noqa: E402

MODES = ["dense", "bm25", "hybrid", "rerank"]


def score(ranked_texts: list[str], gold: str) -> tuple[int | None, int]:
    """(1-based rank of the first relevant chunk or None, number of TOC chunks)."""
    pat = re.compile(gold, re.I)
    rank = next((i for i, t in enumerate(ranked_texts, 1) if pat.search(t)), None)
    return rank, sum(1 for t in ranked_texts if is_toc_chunk(t))


def _ranked(index_dir, q: str, k: int, mode: str):
    if mode == "bm25":
        return _bm25(str(index_dir)).search(q, k)
    return retrieve(index_dir, q, k=k, mode=mode)


def evaluate(index_dir: str | Path, questions: list[dict], k: int = 4, mode: str = "hybrid") -> dict:
    rows = []
    for item in questions:
        texts = [d.page_content for d in _ranked(index_dir, item["q"], k, mode)]
        rank, toc = score(texts, item["gold"])
        rows.append({"q": item["q"], "rank": rank, "toc": toc})
    n = len(rows) or 1
    return {
        "k": k, "mode": mode, "questions": len(rows),
        "recall": sum(r["rank"] is not None for r in rows) / n,
        "mrr": sum(1 / r["rank"] for r in rows if r["rank"]) / n,
        "toc_share": sum(r["toc"] for r in rows) / (n * k),
        "rows": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", help="index directory (default: newest)")
    ap.add_argument("--set", default=str(Path(__file__).resolve().parent.parent / "eval" / "bradley_rag.json"))
    ap.add_argument("-k", type=int, default=4, help="top-k (the Q&A agent uses 4)")
    ap.add_argument("--mode", default="all", choices=MODES + ["all"])
    args = ap.parse_args()
    index = args.index or (list_indexes() or [{}])[0].get("path")
    if not index:
        sys.exit("No RAG index found - run a reconnaissance first.")
    questions = json.loads(Path(args.set).read_text(encoding="utf-8"))["questions"]
    modes = MODES if args.mode == "all" else [args.mode]
    results = {m: evaluate(index, questions, args.k, m) for m in modes}

    print(f"index: {index}  ({len(questions)} questions, k={args.k}; numbers are the rank of the first relevant chunk)")
    print("  " + "".join(f"{m:>8}" for m in modes) + "  question")
    for i, item in enumerate(questions):
        ranks = [results[m]["rows"][i]["rank"] for m in modes]
        print("  " + "".join(f"{(str(r) if r else '-'):>8}" for r in ranks) + f"  {item['q']}")
    print()
    for m, res in results.items():
        print(f"  {m:>6}: recall@{res['k']} {res['recall']:.2f}   MRR@{res['k']} {res['mrr']:.2f}   "
              f"TOC share {res['toc_share']:.0%}")


if __name__ == "__main__":
    main()
