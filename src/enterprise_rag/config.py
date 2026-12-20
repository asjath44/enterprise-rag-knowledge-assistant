"""Runtime configuration from environment variables (all optional)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class Settings:
    docs_dir: Path = PROJECT_ROOT / "data" / "sample_docs"
    storage_dir: Path = PROJECT_ROOT / "storage"
    chunk_chars: int = 900
    chunk_overlap: int = 150
    top_k: int = 5
    # Optional hosted-LLM answer synthesis. Disabled by default: the system
    # is fully functional offline with extractive, citation-grounded answers.
    use_llm: bool = False
    llm_api_key: str = ""
    llm_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-4o-mini"

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            docs_dir=Path(os.getenv("RAG_DOCS_DIR", cls.docs_dir)),
            storage_dir=Path(os.getenv("RAG_STORAGE_DIR", cls.storage_dir)),
            chunk_chars=int(os.getenv("RAG_CHUNK_CHARS", cls.chunk_chars)),
            chunk_overlap=int(os.getenv("RAG_CHUNK_OVERLAP", cls.chunk_overlap)),
            top_k=int(os.getenv("RAG_TOP_K", cls.top_k)),
            use_llm=os.getenv("RAG_USE_LLM", "0").lower() in {"1", "true", "yes"},
            llm_api_key=os.getenv("LLM_API_KEY", os.getenv("OPENAI_API_KEY", "")),
            llm_base_url=os.getenv("LLM_BASE_URL", cls.llm_base_url),
            llm_model=os.getenv("LLM_MODEL", cls.llm_model),
        )
