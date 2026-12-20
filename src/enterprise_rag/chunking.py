"""Document model and sentence-aware chunking with rich metadata."""
from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field

from .text import slugify, split_sentences


@dataclass
class Section:
    heading: str
    text: str
    page: int | None = None


@dataclass
class Document:
    title: str
    source: str                 # file path or URL the document came from
    doc_type: str               # markdown | text | pdf | web
    sections: list[Section] = field(default_factory=list)
    synthetic: bool = False

    @property
    def doc_id(self) -> str:
        return slugify(self.title)

    @property
    def full_text(self) -> str:
        return "\n\n".join(s.text for s in self.sections)


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    source: str
    doc_type: str
    section: str
    page: int | None
    chunk_index: int
    text: str

    def citation(self) -> str:
        if self.page is not None:
            return f"{self.title}, p. {self.page}"
        if self.section and self.section.lower() not in {"introduction", "untitled"}:
            return f"{self.title}, § {self.section}"
        return self.title

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Chunk":
        return cls(**data)


def _chunk_id(doc_id: str, index: int, text: str) -> str:
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:8]
    return f"{doc_id}::{index:03d}::{digest}"


def chunk_document(
    doc: Document,
    *,
    max_chars: int = 900,
    overlap_chars: int = 150,
) -> list[Chunk]:
    """Split a document into overlapping, sentence-aware chunks.

    Chunks never cross a section or page boundary, so every citation can
    point at an exact section (Markdown/text/web) or page (PDF).
    """
    if max_chars < 200:
        raise ValueError("max_chars must be at least 200")
    overlap_chars = max(0, min(overlap_chars, max_chars // 2))

    chunks: list[Chunk] = []
    index = 0
    for section in doc.sections:
        sentences = split_sentences(section.text)
        if not sentences:
            continue
        current: list[str] = []
        current_len = 0

        def flush() -> None:
            nonlocal index
            text = " ".join(current).strip()
            if not text:
                return
            chunks.append(
                Chunk(
                    chunk_id=_chunk_id(doc.doc_id, index, text),
                    doc_id=doc.doc_id,
                    title=doc.title,
                    source=doc.source,
                    doc_type=doc.doc_type,
                    section=section.heading,
                    page=section.page,
                    chunk_index=index,
                    text=text,
                )
            )
            index += 1

        for sentence in sentences:
            # A single very long sentence is hard-split so no chunk explodes.
            pieces = (
                [sentence[i:i + max_chars] for i in range(0, len(sentence), max_chars)]
                if len(sentence) > max_chars
                else [sentence]
            )
            for piece in pieces:
                if current and current_len + 1 + len(piece) > max_chars:
                    flush()
                    # Carry an overlap tail into the next chunk for context.
                    tail: list[str] = []
                    tail_len = 0
                    for prev in reversed(current):
                        if tail_len + len(prev) > overlap_chars:
                            break
                        tail.insert(0, prev)
                        tail_len += len(prev) + 1
                    current = tail
                    current_len = tail_len
                current.append(piece)
                current_len += len(piece) + 1
        flush()
    return chunks


def chunk_documents(
    docs: list[Document],
    *,
    max_chars: int = 900,
    overlap_chars: int = 150,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for doc in docs:
        chunks.extend(
            chunk_document(doc, max_chars=max_chars, overlap_chars=overlap_chars)
        )
    return chunks
