"""FastAPI service for the Enterprise RAG Knowledge Assistant.

Run from the project root:
    PYTHONPATH=src uvicorn api.main:app --reload --port 8000
Then open http://localhost:8000/docs
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fastapi import FastAPI, HTTPException  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from enterprise_rag import Settings, build_assistant  # noqa: E402
from enterprise_rag.chunking import chunk_document  # noqa: E402
from enterprise_rag.ingestion import load_url  # noqa: E402
from enterprise_rag.retrieval import HybridRetriever  # noqa: E402

app = FastAPI(
    title="Enterprise RAG Knowledge Assistant",
    description=(
        "Citation-grounded answers over enterprise documents. "
        "Offline-first: no API key required."
    ),
    version="1.0.0",
)

_settings = Settings.from_env()
_assistant = build_assistant(settings=_settings)


class HistoryMessage(BaseModel):
    role: str
    content: str


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, examples=["How many annual leave days do I get?"])
    history: list[HistoryMessage] = []
    top_k: int = Field(5, ge=1, le=20)


class FeedbackRequest(BaseModel):
    question: str
    answer: str
    rating: str = Field(..., pattern="^(up|down)$")
    citations: list[str] = []
    comment: str = ""


class IngestUrlRequest(BaseModel):
    url: str


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "documents": len({c.doc_id for c in _assistant.retriever.chunks}),
        "chunks": len(_assistant.retriever.chunks),
        "mode": "llm" if (_settings.use_llm and _settings.llm_api_key) else "extractive-offline",
    }


@app.get("/documents")
def documents() -> dict:
    docs: dict[str, dict] = {}
    for chunk in _assistant.retriever.chunks:
        entry = docs.setdefault(
            chunk.doc_id,
            {
                "title": chunk.title,
                "source": chunk.source,
                "doc_type": chunk.doc_type,
                "chunks": 0,
                "pages": set(),
            },
        )
        entry["chunks"] += 1
        if chunk.page is not None:
            entry["pages"].add(chunk.page)
    return {
        "documents": [
            {**d, "pages": sorted(d["pages"])} for d in docs.values()
        ]
    }


@app.post("/ask")
def ask(request: AskRequest) -> dict:
    answer = _assistant.ask(
        request.question,
        history=[h.model_dump() for h in request.history],
        top_k=request.top_k,
    )
    return answer.to_dict()


@app.post("/feedback")
def feedback(request: FeedbackRequest) -> dict:
    if _assistant.feedback_store is None:
        raise HTTPException(status_code=503, detail="Feedback store disabled")
    record = _assistant.feedback_store.log_feedback(
        question=request.question,
        answer=request.answer,
        rating=request.rating,
        citations=request.citations,
        comment=request.comment,
    )
    return {"status": "recorded", "record": record}


@app.get("/admin/summary")
def admin_summary() -> dict:
    if _assistant.feedback_store is None:
        raise HTTPException(status_code=503, detail="Feedback store disabled")
    return _assistant.feedback_store.admin_summary()


@app.get("/admin/failed-questions")
def failed_questions(limit: int = 50) -> dict:
    if _assistant.feedback_store is None:
        raise HTTPException(status_code=503, detail="Feedback store disabled")
    return {"failed_questions": _assistant.feedback_store.failed_questions(limit)}


@app.post("/ingest/url")
def ingest_url(request: IngestUrlRequest) -> dict:
    """Fetch a web page, chunk it and add it to the live index."""
    try:
        doc = load_url(request.url)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not ingest URL: {exc}") from exc
    new_chunks = chunk_document(
        doc,
        max_chars=_settings.chunk_chars,
        overlap_chars=_settings.chunk_overlap,
    )
    existing = [
        c for c in _assistant.retriever.chunks if c.doc_id != doc.doc_id
    ]
    _assistant.retriever = HybridRetriever(existing + new_chunks)
    return {
        "status": "ingested",
        "title": doc.title,
        "chunks_added": len(new_chunks),
        "total_chunks": len(_assistant.retriever.chunks),
    }
