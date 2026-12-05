"""Recall@K and MRR over a hand-labelled question set.

Relevance is defined by evidence quotes rather than chunk ids, so labels survive re-chunking.
"""
import re

from .retrieval import MODES

KS = (1, 3, 5, 10)


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def score_ranking(results: list[dict], item: dict) -> tuple[dict[int, float], float]:
    evidence = [_norm(e) for e in item["evidence"]]
    found_at: list[set[int]] = []
    for result in results:
        same_doc = not item.get("document") or result["filename"] == item["document"]
        text = _norm(result["text"])
        found_at.append({i for i, e in enumerate(evidence) if same_doc and e in text})
    recall = {k: len(set().union(*found_at[:k])) / len(evidence) for k in KS}
    rr = next((1.0 / rank for rank, found in enumerate(found_at, start=1) if found), 0.0)
    return recall, rr


def evaluate(retriever, questions: list[dict], modes=MODES) -> dict:
    if not questions:
        raise ValueError("Add at least one question to evaluate.")
    report = {"questions": len(questions), "modes": {}, "details": []}
    details = [{"question": q["question"], "ranks": {}} for q in questions]
    for mode in modes:
        totals, mrr = {k: 0.0 for k in KS}, 0.0
        for item, detail in zip(questions, details):
            recall, rr = score_ranking(retriever.search(item["question"], k=max(KS), mode=mode), item)
            for k in KS:
                totals[k] += recall[k]
            mrr += rr
            detail["ranks"][mode] = round(1 / rr) if rr else None
        n = len(questions)
        report["modes"][mode] = {"recall": {str(k): round(totals[k] / n, 4) for k in KS}, "mrr": round(mrr / n, 4)}
    report["details"] = details
    return report
