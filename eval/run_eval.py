"""Evaluate the assistant on the golden question set.

Run from the project root:
    PYTHONPATH=src python eval/run_eval.py

Metrics (definitions are deliberately honest about what they measure):
- recall@5: for answerable questions, the expected document appears in the
  top-5 retrieved chunks.
- citation_accuracy: the answer cites the expected document at least once.
- answer_keyword_coverage ("faithfulness proxy"): share of expected answer
  keywords present in the answer text. This is a cheap proxy, NOT a true
  faithfulness judgement; true faithfulness needs human or LLM judging.
  It is paired with citation_coverage: share of answer sentences that carry
  a citation (extractive mode should be 1.0 by construction).
- refusal_accuracy: unanswerable questions that were correctly refused.
- false_refusal_rate: answerable questions wrongly refused.
- latency_ms: wall-clock per question on this machine (mean / p50 / p95).
- cost_per_query_usd: 0.0 in offline extractive mode (no API calls are made).

Also runs a chunk-size comparison (500 / 900 / 1400 chars) for recall@5.
Outputs: eval/results.json and eval/results.csv
"""
from __future__ import annotations

import csv
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from enterprise_rag import RAGAssistant, Settings  # noqa: E402
from enterprise_rag.chunking import chunk_documents  # noqa: E402
from enterprise_rag.ingestion import load_directory  # noqa: E402
from enterprise_rag.retrieval import HybridRetriever  # noqa: E402

GOLDEN = ROOT / "eval" / "golden_questions.jsonl"


def load_golden() -> list[dict]:
    return [
        json.loads(line)
        for line in GOLDEN.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def build(chunk_chars: int) -> RAGAssistant:
    settings = Settings(chunk_chars=chunk_chars)
    docs = load_directory(settings.docs_dir)
    chunks = chunk_documents(
        docs, max_chars=chunk_chars, overlap_chars=min(150, chunk_chars // 4)
    )
    return RAGAssistant(HybridRetriever(chunks), settings=settings)


def evaluate(assistant: RAGAssistant, golden: list[dict]) -> tuple[dict, list[dict]]:
    rows: list[dict] = []
    for item in golden:
        start = time.perf_counter()
        answer = assistant.ask(item["question"], log_failures=False)
        latency = (time.perf_counter() - start) * 1000
        retrieved_titles = [r["title"] for r in answer.retrieved]
        cited_titles = [c["title"] for c in answer.citations]
        keywords = item["expected_keywords"]
        hits = [
            kw for kw in keywords if kw.lower() in answer.text.lower()
        ]
        sentences = [
            ln for ln in answer.text.splitlines() if ln.strip().startswith("- ")
        ]
        cited_sentences = [ln for ln in sentences if "[" in ln and "]" in ln]
        rows.append(
            {
                "id": item["id"],
                "category": item["category"],
                "question": item["question"],
                "answerable": item["answerable"],
                "expected_doc": item["expected_doc"] or "",
                "refused": answer.refused,
                "recall_at_5": (
                    item["expected_doc"] in retrieved_titles
                    if item["answerable"] else ""
                ),
                "citation_correct": (
                    item["expected_doc"] in cited_titles
                    if item["answerable"] else ""
                ),
                "keyword_coverage": (
                    round(len(hits) / len(keywords), 4) if keywords else ""
                ),
                "citation_coverage": (
                    round(len(cited_sentences) / len(sentences), 4)
                    if sentences else ""
                ),
                "confidence": round(answer.confidence, 4),
                "latency_ms": round(latency, 2),
                "answer": answer.text.replace("\n", " | "),
            }
        )

    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]
    latencies = sorted(r["latency_ms"] for r in rows)

    def pct(values: list[float], q: float) -> float:
        if not values:
            return 0.0
        idx = min(len(values) - 1, int(round(q * (len(values) - 1))))
        return values[idx]

    by_category: dict[str, list[bool]] = defaultdict(list)
    for row in answerable:
        by_category[row["category"]].append(bool(row["recall_at_5"]))

    metrics = {
        "questions_total": len(rows),
        "answerable": len(answerable),
        "unanswerable": len(unanswerable),
        "recall_at_5": round(
            sum(bool(r["recall_at_5"]) for r in answerable) / len(answerable), 4
        ),
        "citation_accuracy": round(
            sum(bool(r["citation_correct"]) for r in answerable) / len(answerable), 4
        ),
        "answer_keyword_coverage_proxy": round(
            statistics.mean(float(r["keyword_coverage"]) for r in answerable), 4
        ),
        "citation_coverage": round(
            statistics.mean(
                float(r["citation_coverage"])
                for r in answerable if r["citation_coverage"] != ""
            ), 4
        ),
        "refusal_accuracy": round(
            sum(bool(r["refused"]) for r in unanswerable) / len(unanswerable), 4
        ),
        "false_refusal_rate": round(
            sum(bool(r["refused"]) for r in answerable) / len(answerable), 4
        ),
        "latency_ms_mean": round(statistics.mean(latencies), 2),
        "latency_ms_p50": round(pct(latencies, 0.50), 2),
        "latency_ms_p95": round(pct(latencies, 0.95), 2),
        "cost_per_query_usd": 0.0,
        "recall_by_category": {
            cat: round(sum(vals) / len(vals), 4)
            for cat, vals in sorted(by_category.items())
        },
    }
    return metrics, rows


def main() -> None:
    golden = load_golden()
    assistant = build(900)
    metrics, rows = evaluate(assistant, golden)
    metrics["chunks_indexed"] = len(assistant.retriever.chunks)
    metrics["documents_indexed"] = len(
        {c.doc_id for c in assistant.retriever.chunks}
    )

    chunk_comparison = {}
    for size in (500, 900, 1400):
        m, _ = evaluate(build(size), golden)
        chunk_comparison[str(size)] = {
            "recall_at_5": m["recall_at_5"],
            "citation_accuracy": m["citation_accuracy"],
            "answer_keyword_coverage_proxy": m["answer_keyword_coverage_proxy"],
        }
    metrics["chunk_size_comparison"] = chunk_comparison

    out_json = ROOT / "eval" / "results.json"
    out_json.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    out_csv = ROOT / "eval" / "results.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(json.dumps(metrics, indent=2))
    print(f"\nWrote {out_json} and {out_csv}")


if __name__ == "__main__":
    main()
