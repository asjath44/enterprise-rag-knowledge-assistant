"""Grounded answer synthesis: cited, extractive by default, LLM optional.

Default mode needs no API key and no network: the answer is assembled from
the most relevant sentences of the retrieved passages, each followed by its
citation. Because every sentence is copied from a source, the system cannot
hallucinate a fact that is not in the knowledge base, and it refuses when
the sources do not actually cover the question.

If ``RAG_USE_LLM=1`` and an API key are provided, the same retrieved passages
are sent to an OpenAI-compatible chat endpoint with a strict grounding
prompt; any failure silently falls back to the extractive answer.
"""
from __future__ import annotations

import json
import re
import time
import urllib.request
from dataclasses import dataclass, field

from .config import Settings
from .feedback import FeedbackStore
from .retrieval import HybridRetriever, SearchResult
from .text import expand_tokens, split_sentences, tokenize

REFUSAL_TEXT = (
    "I could not find this in the knowledge base, so I will not guess. "
    "Try rephrasing, or ask the document owner to add this information. "
    "Your question has been logged for the admin review queue."
)

_FOLLOWUP_HINTS = {
    "it", "that", "this", "they", "them", "those", "these", "there",
    "same", "also", "instead", "more",
}


@dataclass
class Answer:
    question: str
    text: str
    citations: list[dict]
    refused: bool
    confidence: float
    latency_ms: float
    mode: str                       # extractive | llm
    retrieved: list[dict] = field(default_factory=list)
    expanded_query: str = ""

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "answer": self.text,
            "citations": self.citations,
            "refused": self.refused,
            "confidence": round(self.confidence, 4),
            "latency_ms": round(self.latency_ms, 2),
            "mode": self.mode,
            "retrieved": self.retrieved,
            "expanded_query": self.expanded_query,
        }


class RAGAssistant:
    def __init__(
        self,
        retriever: HybridRetriever,
        *,
        settings: Settings | None = None,
        feedback_store: FeedbackStore | None = None,
        min_coverage: float = 0.34,
        min_weighted_coverage: float = 0.30,
        min_score: float = 0.22,
    ) -> None:
        self.retriever = retriever
        self.settings = settings or Settings.from_env()
        self.feedback_store = feedback_store
        self.min_coverage = min_coverage
        self.min_weighted_coverage = min_weighted_coverage
        self.min_score = min_score

    # -- follow-ups ---------------------------------------------------------
    @staticmethod
    def expand_followup(question: str, history: list[dict] | None) -> str:
        """Rewrite a follow-up into a standalone query using chat history."""
        if not history:
            return question
        tokens = tokenize(question, keep_stopwords=True)
        lowered = question.lower().strip()
        is_followup = (
            len(tokens) <= 5
            or any(t in _FOLLOWUP_HINTS for t in tokens)
            or lowered.startswith(("and ", "what about", "how about", "why", "when"))
        )
        if not is_followup:
            return question
        previous_questions = [
            h.get("content", "") for h in history if h.get("role") == "user"
        ]
        if not previous_questions:
            return question
        context_terms = " ".join(tokenize(previous_questions[-1]))
        return f"{question} {context_terms}".strip()

    # -- confidence / refusal ------------------------------------------------
    def _is_answerable(self, query: str, results: list[SearchResult]) -> bool:
        if not results:
            return False
        best = results[0]
        weighted = self.retriever.weighted_coverage(query, best.chunk)
        unknown_share = self.retriever.unknown_term_share(query)
        return (
            best.score >= self.min_score
            and best.coverage >= self.min_coverage
            and weighted >= self.min_weighted_coverage
            and (unknown_share <= 0.50 or best.score >= 0.75)
        )

    # -- extractive synthesis -------------------------------------------------
    @staticmethod
    def _select_sentences(
        query: str, results: list[SearchResult], max_sentences: int = 4
    ) -> list[tuple[str, SearchResult]]:
        query_terms = set(expand_tokens(tokenize(query)))
        scored: list[tuple[float, int, str, SearchResult]] = []
        seen: set[str] = set()
        top_score = results[0].score if results else 0.0
        for rank, result in enumerate(results[:3]):
            # Skip weak tail results: their sentences add noise, not proof.
            if rank > 0 and result.score < 0.55 * top_score:
                continue
            for sentence in split_sentences(result.chunk.text):
                key = sentence.lower()[:80]
                if key in seen or len(sentence) < 25:
                    continue
                seen.add(key)
                sent_terms = set(tokenize(sentence))
                overlap = len(query_terms & sent_terms)
                if overlap < 2 and rank > 0:
                    continue
                if overlap == 0:
                    continue
                numbers = [t for t in query_terms if any(c.isdigit() for c in t)]
                number_bonus = 1.5 if numbers and all(
                    n in sentence for n in numbers
                ) else 0.0
                score = overlap + number_bonus + (0.6 if rank == 0 else 0.0)
                scored.append((score, rank, sentence, result))
        scored.sort(key=lambda item: (-item[0], item[1]))
        chosen = scored[:max_sentences]
        # Keep reading order by source rank for a coherent answer.
        chosen.sort(key=lambda item: item[1])
        return [(sentence, result) for _, _, sentence, result in chosen]

    def _extractive_answer(
        self, query: str, results: list[SearchResult]
    ) -> tuple[str, list[dict]]:
        selected = self._select_sentences(query, results)
        if not selected:  # fall back to the top passage verbatim
            top = results[0]
            selected = [(top.chunk.text[:400].strip(), top)]
        lines: list[str] = []
        citations: list[dict] = []
        seen_citations: set[str] = set()
        for sentence, result in selected:
            citation = result.chunk.citation()
            lines.append(f"- {sentence} [{citation}]")
            if citation not in seen_citations:
                seen_citations.add(citation)
                citations.append(
                    {
                        "citation": citation,
                        "title": result.chunk.title,
                        "section": result.chunk.section,
                        "page": result.chunk.page,
                        "source": result.chunk.source,
                        "chunk_id": result.chunk.chunk_id,
                    }
                )
        return "\n".join(lines), citations

    # -- optional hosted LLM --------------------------------------------------
    @staticmethod
    def build_llm_prompt(question: str, results: list[SearchResult]) -> str:
        passages = "\n\n".join(
            f"[{r.chunk.citation()}]\n{r.chunk.text}" for r in results[:4]
        )
        return (
            "Answer the employee question using ONLY the passages below. "
            "Cite every factual sentence with its bracketed citation exactly "
            "as shown. If the passages do not answer the question, reply "
            "exactly: NOT_IN_SOURCES.\n\n"
            f"Passages:\n{passages}\n\nQuestion: {question}\nAnswer:"
        )

    def _llm_answer(
        self, question: str, results: list[SearchResult]
    ) -> str | None:
        settings = self.settings
        if not (settings.use_llm and settings.llm_api_key):
            return None
        payload = json.dumps(
            {
                "model": settings.llm_model,
                "messages": [
                    {
                        "role": "user",
                        "content": self.build_llm_prompt(question, results),
                    }
                ],
                "temperature": 0,
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            f"{settings.llm_base_url.rstrip('/')}/chat/completions",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {settings.llm_api_key}",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                data = json.loads(response.read().decode("utf-8"))
            text = data["choices"][0]["message"]["content"].strip()
        except Exception:
            return None
        if not text or text == "NOT_IN_SOURCES" or "[" not in text:
            return None
        return text

    # -- main entry point -----------------------------------------------------
    def ask(
        self,
        question: str,
        *,
        history: list[dict] | None = None,
        top_k: int | None = None,
        log_failures: bool = True,
    ) -> Answer:
        start = time.perf_counter()
        expanded = self.expand_followup(question, history)
        results = self.retriever.search(
            expanded, top_k=top_k or self.settings.top_k
        )
        retrieved = [r.to_dict() for r in results]
        confidence = results[0].score if results else 0.0

        if not self._is_answerable(expanded, results):
            if log_failures and self.feedback_store is not None:
                self.feedback_store.log_failed(
                    question=question,
                    reason="refused_no_source",
                    best_score=round(confidence, 4),
                    citations=[r.chunk.citation() for r in results[:2]],
                )
            return Answer(
                question=question,
                text=REFUSAL_TEXT,
                citations=[],
                refused=True,
                confidence=confidence,
                latency_ms=(time.perf_counter() - start) * 1000,
                mode="extractive",
                retrieved=retrieved,
                expanded_query=expanded,
            )

        llm_text = self._llm_answer(question, results)
        if llm_text:
            text, mode = llm_text, "llm"
            _, citations = self._extractive_answer(expanded, results)
        else:
            text, citations = self._extractive_answer(expanded, results)
            mode = "extractive"

        return Answer(
            question=question,
            text=text,
            citations=citations,
            refused=False,
            confidence=confidence,
            latency_ms=(time.perf_counter() - start) * 1000,
            mode=mode,
            retrieved=retrieved,
            expanded_query=expanded,
        )


def build_assistant(
    *,
    settings: Settings | None = None,
    with_feedback: bool = True,
) -> RAGAssistant:
    """Wire ingestion -> chunking -> retrieval -> assistant from settings."""
    from .chunking import chunk_documents
    from .ingestion import load_directory

    settings = settings or Settings.from_env()
    docs = load_directory(settings.docs_dir)
    if not docs:
        raise ValueError(f"No supported documents found in {settings.docs_dir}")
    chunks = chunk_documents(
        docs,
        max_chars=settings.chunk_chars,
        overlap_chars=settings.chunk_overlap,
    )
    store = FeedbackStore(settings.storage_dir) if with_feedback else None
    return RAGAssistant(
        HybridRetriever(chunks), settings=settings, feedback_store=store
    )


def citation_labels(answer_text: str) -> list[str]:
    """Extract [citation] labels from an answer (used by the evaluator)."""
    return re.findall(r"\[([^\]]+)\]", answer_text)
