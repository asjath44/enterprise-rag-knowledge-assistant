"""Enterprise RAG Knowledge Assistant (offline-first, citation-grounded)."""
from .assistant import Answer, RAGAssistant, build_assistant
from .chunking import Chunk, Document, Section, chunk_document, chunk_documents
from .config import Settings
from .feedback import FeedbackStore
from .ingestion import load_directory, load_document, load_url
from .retrieval import HybridRetriever, SearchResult

__all__ = [
    "Answer",
    "Chunk",
    "Document",
    "FeedbackStore",
    "HybridRetriever",
    "RAGAssistant",
    "SearchResult",
    "Section",
    "Settings",
    "build_assistant",
    "chunk_document",
    "chunk_documents",
    "load_directory",
    "load_document",
    "load_url",
]

__version__ = "1.0.0"
