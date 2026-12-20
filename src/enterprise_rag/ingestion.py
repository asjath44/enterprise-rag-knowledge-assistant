"""Ingestion for Markdown, plain text, PDF (page-aware) and web URLs.

Only the standard library is required. PDF support uses ``pypdf`` when it is
installed and raises a clear, actionable error otherwise.
"""
from __future__ import annotations

import re
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

from .chunking import Document, Section

SUPPORTED_SUFFIXES = {".md", ".markdown", ".txt", ".pdf"}


def _clean(text: str) -> str:
    text = text.replace("\r\n", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _is_synthetic(text: str) -> bool:
    return "synthetic sample" in text[:600].lower()


def load_markdown_or_text(path: Path) -> Document:
    raw = path.read_text(encoding="utf-8", errors="replace")
    doc_type = "markdown" if path.suffix.lower() in {".md", ".markdown"} else "text"

    title = path.stem.replace("_", " ").replace("-", " ").title()
    sections: list[Section] = []
    heading = "Introduction"
    buffer: list[str] = []

    def flush() -> None:
        text = _clean("\n".join(buffer))
        # Drop markdown emphasis/links so retrieval sees plain prose.
        text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
        text = text.replace("**", "").replace("__", "").replace("`", "")
        if text:
            sections.append(Section(heading=heading, text=text))

    for line in raw.splitlines():
        stripped = line.strip()
        if stripped.startswith("# "):
            title = stripped[2:].strip() or title
            continue
        if stripped.startswith("## "):
            flush()
            buffer = []
            heading = stripped[3:].strip()
            continue
        if stripped.startswith("### "):
            buffer.append(stripped[4:].strip() + ".")
            continue
        if stripped.startswith(">"):
            continue  # blockquote banners (e.g. the synthetic-data notice)
        buffer.append(re.sub(r"^[-*]\s+", "", stripped))
    flush()

    if not sections:
        sections = [Section(heading="Introduction", text=_clean(raw))]
    return Document(
        title=title,
        source=str(path),
        doc_type=doc_type,
        sections=sections,
        synthetic=_is_synthetic(raw),
    )


def load_pdf(path: Path) -> Document:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise RuntimeError(
            "PDF ingestion needs the 'pypdf' package: pip install pypdf"
        ) from exc

    reader = PdfReader(str(path))
    title = path.stem.replace("_", " ").replace("-", " ").title()
    if reader.metadata and reader.metadata.title:
        title = str(reader.metadata.title).strip() or title

    sections: list[Section] = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = _clean(page.extract_text() or "")
        if not text:
            continue
        # First short line of a page usually acts as its heading.
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        heading = lines[0] if lines and len(lines[0]) <= 80 else f"Page {page_number}"
        # Remove the heading line from the body so it is not glued onto the
        # first sentence of the page during chunking.
        body = "\n".join(lines[1:]) if len(lines) > 1 else text
        sections.append(Section(heading=heading, text=_clean(body), page=page_number))

    if not sections:
        raise ValueError(f"No extractable text found in PDF: {path}")
    return Document(
        title=title,
        source=str(path),
        doc_type="pdf",
        sections=sections,
        synthetic=_is_synthetic(sections[0].text),
    )


class _TextExtractor(HTMLParser):
    """Minimal readable-text extractor (no third-party HTML dependency)."""

    _SKIP = {"script", "style", "nav", "footer", "header", "noscript"}

    def __init__(self) -> None:
        super().__init__()
        self.title = ""
        self._in_title = False
        self._skip_depth = 0
        self._heading: str | None = None
        self.sections: list[Section] = []
        self._buffer: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag in self._SKIP:
            self._skip_depth += 1
        elif tag == "title":
            self._in_title = True
        elif tag in {"h1", "h2", "h3"}:
            self._flush()
            self._heading = ""

    def handle_endtag(self, tag):
        if tag in self._SKIP and self._skip_depth:
            self._skip_depth -= 1
        elif tag == "title":
            self._in_title = False
        elif tag in {"p", "li", "div", "br"}:
            self._buffer.append("\n")

    def handle_data(self, data):
        if self._skip_depth:
            return
        text = data.strip()
        if not text:
            return
        if self._in_title:
            self.title += text
        elif self._heading is not None and not self._buffer:
            self._heading = text
            self._buffer.append("\n")
        else:
            self._buffer.append(text + " ")

    def _flush(self):
        text = _clean("".join(self._buffer))
        if text:
            self.sections.append(
                Section(heading=self._heading or "Introduction", text=text)
            )
        self._buffer = []
        self._heading = None

    def finish(self) -> list[Section]:
        self._flush()
        return self.sections


def load_url(url: str, *, timeout: int = 15) -> Document:
    request = urllib.request.Request(
        url, headers={"User-Agent": "enterprise-rag-assistant/1.0"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
        html = response.read().decode("utf-8", errors="replace")
    parser = _TextExtractor()
    parser.feed(html)
    sections = parser.finish()
    if not sections:
        raise ValueError(f"No readable text found at URL: {url}")
    return Document(
        title=parser.title.strip() or url,
        source=url,
        doc_type="web",
        sections=sections,
    )


def load_document(path: str | Path) -> Document:
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        return load_pdf(path)
    if path.suffix.lower() in SUPPORTED_SUFFIXES:
        return load_markdown_or_text(path)
    raise ValueError(f"Unsupported file type: {path.suffix} ({path})")


def load_directory(directory: str | Path) -> list[Document]:
    directory = Path(directory)
    docs: list[Document] = []
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
            docs.append(load_document(path))
    return docs
