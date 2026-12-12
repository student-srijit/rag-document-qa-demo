"""Measure the demo on a fixed question set and print an honest report.

Usage:  python eval/run_eval.py [tfidf|embedding] [min_score]

For each answerable question it checks:
  top1    the best passage comes from the expected file
  top3    one of the 3 shown passages comes from the expected file
  fact3   the expected fact appears in one of the 3 shown passages
  fact    the expected fact appears in the final answer text
For questions the documents cannot answer it checks that the bot refuses.
"hard_unknown" questions are about the same topic as the documents but are not
covered; they are reported separately because they are the hardest to refuse.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag_demo.answer import answer_question  # noqa: E402
from rag_demo.app import DEFAULT_MIN_SCORE  # noqa: E402
from rag_demo.chunking import load_documents  # noqa: E402
from rag_demo.retriever import build_retriever  # noqa: E402


def main() -> None:
    kind = sys.argv[1] if len(sys.argv) > 1 else "auto"
    retriever = build_retriever(
        load_documents(ROOT / "docs", max_words=int(os.environ.get("RAG_MAX_WORDS", "80"))), kind
    )
    min_score = (
        float(sys.argv[2])
        if len(sys.argv) > 2
        else DEFAULT_MIN_SCORE.get(retriever.name, 0.2)
    )
    data = json.loads((ROOT / "eval" / "questions.json").read_text(encoding="utf-8"))

    top1 = top3 = fact3 = fact = answered = 0
    misses = []
    for item in data["answerable"]:
        hits = retriever.search(item["q"], k=3)
        result = answer_question(item["q"], retriever, min_score=min_score)
        ok1 = hits[0].chunk.source == item["file"]
        ok3 = any(h.chunk.source == item["file"] for h in hits)
        okf3 = any(item["fact"].lower() in h.chunk.text.lower() for h in hits)
        okf = item["fact"].lower() in result.text.lower()
        top1 += ok1
        top3 += ok3
        fact3 += okf3
        fact += okf
        answered += result.answered
        if not (ok1 and okf):
            misses.append((item["q"], hits[0].score, ok1, okf3, okf, result.text))

    def refused(question: str) -> tuple[bool, float]:
        result = answer_question(question, retriever, min_score=min_score)
        best = retriever.search(question, k=1)[0].score
        return (not result.answered), best

    oos = [refused(q) for q in data["out_of_scope"]]
    hard = [refused(q) for q in data["hard_unknown"]]

    n = len(data["answerable"])
    print(f"retriever={retriever.name} min_score={min_score}")
    print(f"answerable ({n}): top1 {top1}/{n}  top3 {top3}/{n}  fact in top3 {fact3}/{n}"
          f"  fact in answer {fact}/{n}  answered {answered}/{n}")
    print(f"out of scope ({len(oos)}): refused {sum(r for r, _ in oos)}/{len(oos)}"
          f"  (best scores {[round(s, 2) for _, s in oos]})")
    print(f"hard unknown ({len(hard)}): refused {sum(r for r, _ in hard)}/{len(hard)}"
          f"  (best scores {[round(s, 2) for _, s in hard]})")
    for q, score, ok1, okf3, okf, text in misses:
        print(f"\nMISS: {q}\n  score {score:.2f} top1={ok1} fact_in_top3={okf3} fact_in_answer={okf}"
              f"\n  answer: {text}")


if __name__ == "__main__":
    main()
