"""Hybrid retrieval: BM25 keyword search + TF-IDF vector search + reranking.

Everything runs locally with the standard library only, so the project works
with no API key, no model download and no network. The vector side uses
word unigrams/bigrams plus character n-grams, which gives a lightweight
"semantic-ish" signal (morphology, typos, compound terms) on top of exact
keyword matching. The interface mirrors a production embedding retriever, so
swapping in sentence-transformers + FAISS later is a contained change.
"""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from .chunking import Chunk
from .text import SYNONYMS, expand_tokens, normalize, stem, tokenize


@dataclass
class SearchResult:
    chunk: Chunk
    score: float            # final blended + reranked score
    bm25_score: float
    vector_score: float
    coverage: float         # share of query content terms present in chunk

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk.chunk_id,
            "title": self.chunk.title,
            "section": self.chunk.section,
            "page": self.chunk.page,
            "citation": self.chunk.citation(),
            "source": self.chunk.source,
            "text": self.chunk.text,
            "score": round(self.score, 4),
            "bm25_score": round(self.bm25_score, 4),
            "vector_score": round(self.vector_score, 4),
            "coverage": round(self.coverage, 4),
        }


def _features(text: str) -> list[str]:
    """Word unigrams/bigrams + character 3-5 grams for the vector index."""
    tokens = tokenize(text)
    feats = list(tokens)
    feats.extend(f"{a}_{b}" for a, b in zip(tokens, tokens[1:]))
    compact = " ".join(tokens)
    for n in (3, 4, 5):
        feats.extend(
            f"#{compact[i:i + n]}" for i in range(max(0, len(compact) - n + 1))
        )
    return feats


class HybridRetriever:
    def __init__(
        self,
        chunks: list[Chunk],
        *,
        bm25_weight: float = 0.55,
        vector_weight: float = 0.45,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if not chunks:
            raise ValueError("HybridRetriever needs at least one chunk")
        self.chunks = chunks
        self.bm25_weight = bm25_weight
        self.vector_weight = vector_weight
        self.k1 = k1
        self.b = b
        self._build()

    # -- index construction -------------------------------------------------
    def _build(self) -> None:
        self._doc_tokens: list[list[str]] = []
        self._term_freqs: list[Counter] = []
        doc_freq: Counter = Counter()
        for chunk in self.chunks:
            # Title/section terms are indexed too: employees often search by
            # the name of the policy, not its body wording.
            tokens = tokenize(f"{chunk.title} {chunk.section} {chunk.text}")
            self._doc_tokens.append(tokens)
            tf = Counter(tokens)
            self._term_freqs.append(tf)
            doc_freq.update(tf.keys())

        n = len(self.chunks)
        self._avg_len = sum(len(t) for t in self._doc_tokens) / max(n, 1)
        self._idf = {
            term: math.log(1 + (n - df + 0.5) / (df + 0.5))
            for term, df in doc_freq.items()
        }

        # TF-IDF vectors (sparse dicts) over word + character features.
        feat_df: Counter = Counter()
        per_chunk_feats: list[Counter] = []
        for chunk in self.chunks:
            feats = Counter(_features(f"{chunk.title} {chunk.section} {chunk.text}"))
            per_chunk_feats.append(feats)
            feat_df.update(feats.keys())
        self._feat_idf = {
            f: math.log((n + 1) / (df + 1)) + 1.0 for f, df in feat_df.items()
        }
        self._vectors: list[dict[str, float]] = []
        self._postings: dict[str, list[int]] = defaultdict(list)
        for idx, feats in enumerate(per_chunk_feats):
            vec = {
                f: (1 + math.log(c)) * self._feat_idf[f] for f, c in feats.items()
            }
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            vec = {f: v / norm for f, v in vec.items()}
            self._vectors.append(vec)
            for f in vec:
                self._postings[f].append(idx)

    # -- scoring ------------------------------------------------------------
    def _bm25(self, query_terms: list[str], idx: int) -> float:
        tf = self._term_freqs[idx]
        doc_len = len(self._doc_tokens[idx]) or 1
        score = 0.0
        for term in query_terms:
            freq = tf.get(term, 0)
            if not freq:
                continue
            idf = self._idf.get(term, 0.0)
            denom = freq + self.k1 * (1 - self.b + self.b * doc_len / self._avg_len)
            score += idf * freq * (self.k1 + 1) / denom
        return score

    def _vector_scores(self, query: str) -> dict[int, float]:
        q_feats = Counter(_features(query))
        q_vec = {
            f: (1 + math.log(c)) * self._feat_idf.get(f, 0.0)
            for f, c in q_feats.items()
            if f in self._feat_idf
        }
        norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0
        q_vec = {f: v / norm for f, v in q_vec.items()}
        scores: dict[int, float] = defaultdict(float)
        for feat, q_weight in q_vec.items():
            for idx in self._postings.get(feat, []):
                scores[idx] += q_weight * self._vectors[idx].get(feat, 0.0)
        return scores

    def search(self, query: str, *, top_k: int = 5) -> list[SearchResult]:
        raw_terms = tokenize(query)
        if not raw_terms:
            return []
        expanded = expand_tokens(raw_terms)
        vector_scores = self._vector_scores(query)

        candidates: set[int] = set(vector_scores)
        for idx, tf in enumerate(self._term_freqs):
            if any(term in tf for term in expanded):
                candidates.add(idx)
        if not candidates:
            return []

        bm25_raw = {idx: self._bm25(expanded, idx) for idx in candidates}
        max_bm25 = max(bm25_raw.values()) or 1.0

        results: list[SearchResult] = []
        for idx in candidates:
            chunk = self.chunks[idx]
            bm25_norm = bm25_raw[idx] / max_bm25
            vec = vector_scores.get(idx, 0.0)
            present = sum(
                1 for t in set(raw_terms)
                if self._term_covered(t, self._term_freqs[idx])
            )
            coverage = present / max(len(set(raw_terms)), 1)
            blended = self.bm25_weight * bm25_norm + self.vector_weight * vec
            final = self._rerank(query, raw_terms, chunk, blended, coverage)
            results.append(
                SearchResult(
                    chunk=chunk,
                    score=final,
                    bm25_score=bm25_norm,
                    vector_score=vec,
                    coverage=coverage,
                )
            )
        results.sort(key=lambda r: r.score, reverse=True)
        return results[:top_k]

    @staticmethod
    def _rerank(
        query: str,
        raw_terms: list[str],
        chunk: Chunk,
        blended: float,
        coverage: float,
    ) -> float:
        """Second-stage reranking with transparent, inspectable features."""
        score = blended
        score += 0.18 * coverage
        haystack = normalize(f"{chunk.title} {chunk.section}")
        title_hits = sum(1 for t in set(raw_terms) if t in haystack)
        score += 0.04 * title_hits
        # Exact phrase match is a strong relevance signal in policy text.
        phrase = " ".join(raw_terms)
        if len(raw_terms) > 2 and phrase in normalize(chunk.text):
            score += 0.12
        # Numbers in the question (days, %, limits) must match the passage.
        numbers = [t for t in raw_terms if any(ch.isdigit() for ch in t)]
        if numbers and all(n in normalize(chunk.text) for n in numbers):
            score += 0.06
        return score

    @staticmethod
    def _term_covered(term: str, present) -> bool:
        """A term counts as covered if it or a known synonym is present."""
        if term in present:
            return True
        return any(stem(syn) in present for syn in SYNONYMS.get(term, []))

    def weighted_coverage(self, query: str, chunk: Chunk) -> float:
        """IDF-weighted share of query terms present in a chunk.

        Rare, distinctive terms (a product name, a city, a policy type)
        count far more than common words, which is what makes refusal work:
        "What is the CEO's salary?" may match generic words, but the
        distinctive terms are absent from every passage.
        """
        terms = set(tokenize(query))
        if not terms:
            return 0.0
        idx = self.chunks.index(chunk)
        present = self._term_freqs[idx]
        # Unknown terms get the maximum IDF: they are the most distinctive.
        max_idf = max(self._idf.values()) if self._idf else 1.0
        total = sum(self._idf.get(t, max_idf) for t in terms)
        covered = sum(
            self._idf.get(t, max_idf)
            for t in terms if self._term_covered(t, present)
        )
        return covered / total if total else 0.0

    def unknown_term_share(self, query: str) -> float:
        """IDF-weighted share of query terms absent from the whole corpus.

        A question about something the knowledge base never mentions (a
        person, a city, a product) contains distinctive unknown terms.
        Synonym keys (``pto``, ``wfh`` ...) are exempt because the synonym
        map already bridges them to corpus vocabulary.
        """
        terms = {t for t in tokenize(query) if t not in SYNONYMS}
        if not terms:
            return 0.0
        max_idf = max(self._idf.values()) if self._idf else 1.0
        total = sum(self._idf.get(t, max_idf) for t in terms)
        unknown = sum(max_idf for t in terms if t not in self._idf)
        return unknown / total if total else 0.0

    # -- persistence --------------------------------------------------------
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps([c.to_dict() for c in self.chunks], indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "HybridRetriever":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls([Chunk.from_dict(d) for d in data])
