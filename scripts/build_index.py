"""Build and persist the chunk index to storage/index.json.

    PYTHONPATH=src python scripts/build_index.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from enterprise_rag import Settings  # noqa: E402
from enterprise_rag.chunking import chunk_documents  # noqa: E402
from enterprise_rag.ingestion import load_directory  # noqa: E402
from enterprise_rag.retrieval import HybridRetriever  # noqa: E402


def main() -> None:
    settings = Settings.from_env()
    docs = load_directory(settings.docs_dir)
    chunks = chunk_documents(
        docs,
        max_chars=settings.chunk_chars,
        overlap_chars=settings.chunk_overlap,
    )
    retriever = HybridRetriever(chunks)
    out = settings.storage_dir / "index.json"
    retriever.save(out)
    print(f"Indexed {len(docs)} documents / {len(chunks)} chunks -> {out}")
    for doc in docs:
        count = sum(1 for c in chunks if c.doc_id == doc.doc_id)
        print(f"  {doc.title} ({doc.doc_type}): {count} chunks")


if __name__ == "__main__":
    main()
