"""Text utilities shared by chunking, retrieval and answer synthesis."""
from __future__ import annotations

import re
import unicodedata

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "what", "when", "where", "who", "whom", "which", "how", "why", "can",
    "could", "should", "would", "do", "does", "did", "i", "you", "we",
    "they", "it", "its", "this", "that", "these", "those", "for", "of",
    "to", "in", "on", "at", "by", "with", "from", "and", "or", "if",
    "then", "than", "as", "into", "about", "after", "before", "during",
    "me", "my", "our", "your", "their", "there", "here", "please", "tell",
    "much", "many", "get", "got", "give", "need", "needs", "want", "know",
}

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_\-]*")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"“])")

# Small, transparent synonym map: helps the offline retriever bridge the gap
# between how employees ask and how policies are written. Kept deliberately
# short and auditable rather than pretending to be a neural embedding model.
SYNONYMS: dict[str, list[str]] = {
    "pto": ["annual", "leave", "vacation"],
    "vacation": ["annual", "leave"],
    "holiday": ["annual", "leave"],
    "wfh": ["remote", "work"],
    "password": ["credential", "authentication"],
    "login": ["sign", "authentication", "access"],
    "mfa": ["multi", "factor", "authentication"],
    "refund": ["reimbursement", "credit"],
    "pay": ["salary", "compensation", "reimbursement"],
    "sick": ["medical", "leave"],
    "laptop": ["device", "equipment"],
    "boss": ["manager"],
    "fire": ["termination", "exit"],
    "quit": ["resignation", "exit", "notice"],
}


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text)
    return text.encode("ascii", "ignore").decode("ascii").lower()


def stem(token: str) -> str:
    """Very light suffix stemming so 'acknowledge' matches 'acknowledges'.

    Deliberately conservative: applied identically to documents and queries,
    so even an imperfect stem still matches itself.
    """
    if len(token) <= 4 or any(ch.isdigit() for ch in token):
        return token
    if token.endswith("ies"):
        return token[:-3] + "y"
    for suffix in ("ing", "edly", "ed", "es", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            return token[: -len(suffix)]
    return token


def tokenize(text: str, *, keep_stopwords: bool = False) -> list[str]:
    tokens = _TOKEN_RE.findall(normalize(text))
    if keep_stopwords:
        return tokens
    return [stem(t) for t in tokens if t not in STOPWORDS and len(t) > 1]


def expand_tokens(tokens: list[str]) -> list[str]:
    """Original tokens plus synonym expansions (originals kept first)."""
    expanded = list(tokens)
    for tok in tokens:
        expanded.extend(SYNONYMS.get(tok, []))
    return expanded


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    parts = _SENTENCE_RE.split(text)
    return [p.strip() for p in parts if len(p.strip()) > 2]


def slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", normalize(value)).strip("-")
    return slug or "document"
