"""Evaluate a same-threshold lower-ranked evidence fallback; not a runtime patch."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

import run_public_documents as baseline
from enterprise_rag import HybridRetriever, RAGAssistant, Settings, chunk_documents


class EvidenceFallback(RAGAssistant):
    """Prototype: use one lower candidate only if it independently passes every check."""

    def _is_answerable(self, query, results):
        eligibility = super()._is_answerable
        if eligibility(query, results):
            return True
        for candidate in results[1:]:
            if eligibility(query, [candidate]):
                # Ask records original retrieval ranks before this call.
                # Restrict fallback synthesis to the independently admitted source.
                results[:] = [candidate]
                return True
        return False


class EvidenceFallbackTest(unittest.TestCase):
    def setUp(self):
        class StubRetriever:
            def weighted_coverage(self, query, chunk):
                return chunk.weighted

            def unknown_term_share(self, query):
                return 0.20 if query == "supported" else 0.60

        self.a = EvidenceFallback(StubRetriever(), settings=Settings(use_llm=False))

    @staticmethod
    def result(score, coverage, weighted):
        return SimpleNamespace(
            score=score, coverage=coverage, chunk=SimpleNamespace(weighted=weighted)
        )

    def test_lower_candidate_must_pass_every_existing_check(self):
        weak = self.result(0.70, 0.60, 0.20)
        qualifying = self.result(0.60, 0.60, 0.35)
        results = [weak, qualifying]
        self.assertTrue(self.a._is_answerable("supported", results))
        self.assertEqual(results, [qualifying])

    def test_no_lower_candidate_bypasses_a_threshold(self):
        results = [
            self.result(0.70, 0.33, 0.40),
            self.result(0.21, 0.90, 0.60),
            self.result(0.66, 0.60, 0.29),
        ]
        snapshot = results[:]
        self.assertFalse(self.a._is_answerable("supported", results))
        self.assertEqual(results, snapshot)

    def test_unknown_terms_rule_is_still_enforced(self):
        results = [self.result(0.52, 0.90, 0.55), self.result(0.63, 0.90, 0.59)]
        self.assertFalse(self.a._is_answerable("unsupported", results))

    def test_when_top_passes_preserve_original_results(self):
        results = [self.result(0.60, 0.90, 0.55), self.result(0.55, 0.50, 0.39)]
        snapshot = results[:]
        self.assertTrue(self.a._is_answerable("supported", results))
        self.assertEqual(results, snapshot)


def compare():
    docs = baseline.as_documents()
    retriever = HybridRetriever(chunk_documents(docs, max_chars=900, overlap_chars=150))
    base = RAGAssistant(retriever, settings=Settings(use_llm=False))
    trial = EvidenceFallback(retriever, settings=Settings(use_llm=False))
    counts = {
        "answerable": 0,
        "unsupported": 0,
        "changed_refusals": 0,
        "changed_outputs": 0,
    }
    diagnostics = []
    for question, gold in baseline.prompts:
        old = base.ask(question)
        new = trial.ask(question)
        counts["answerable" if gold else "unsupported"] += 1
        counts["changed_refusals"] += old.refused != new.refused
        counts["changed_outputs"] += (
            old.text != new.text or old.citations != new.citations
        )
        if gold and old.refused:
            candidates = retriever.search(question, top_k=5)
            diagnostics.append(
                {
                    "question": question,
                    "expected_source": gold,
                    "unknown_term_share": round(
                        retriever.unknown_term_share(question), 6
                    ),
                    "candidates": [
                        {
                            "title": item.chunk.title,
                            "score": round(item.score, 6),
                            "coverage": round(item.coverage, 6),
                            "weighted_coverage": round(
                                retriever.weighted_coverage(question, item.chunk), 6
                            ),
                            "passes_unchanged_gate": base._is_answerable(
                                question, [item]
                            ),
                        }
                        for item in candidates
                    ],
                }
            )
    return {"counts": counts, "false_refusal_diagnostics": diagnostics}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(EvidenceFallbackTest)
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        raise SystemExit(1)
    result = compare()
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["counts"], indent=2))
