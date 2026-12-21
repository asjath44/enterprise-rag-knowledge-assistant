"""Compare lexical, pretrained embedding, and hybrid search on fixed public-document fixtures.

Run from repository root:
  python -m pip install -r eval/pep/requirements.txt
  PYTHONPATH=src python eval/pep/run.py --output /tmp/pep-results.json

Only a public model is fetched on first run. Queries and documents are encoded
locally. Corpus and scores are not sent to a hosted model. No repository
search parameters are changed.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import onnxruntime as ort
from sklearn.feature_extraction.text import TfidfVectorizer
from tokenizers import Tokenizer

from enterprise_rag import (
    Document,
    HybridRetriever,
    RAGAssistant,
    Section,
    Settings,
    chunk_documents,
)

HERE = Path(__file__).resolve().parent
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MODEL_FILE = "onnx/model_quint8_avx2.onnx"
TOKENIZER_FILE = "tokenizer.json"
METHODS = ("lexical_tfidf", "dense_minilm", "hybrid_rrf", "existing_repo_hybrid")
RRF_K = 60


def download(name: str, directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / Path(name).name
    if not path.exists():
        with urlopen(
            f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}", timeout=90
        ) as response:
            data = response.read()
        temporary = path.with_suffix(path.suffix + ".part")
        temporary.write_bytes(data)
        temporary.replace(path)
    return path


def read_records(path: Path) -> list[dict]:
    raw = path.read_text(encoding="utf-8").strip()
    return (
        json.loads(raw)
        if raw.startswith("[")
        else [json.loads(line) for line in raw.splitlines() if line.strip()]
    )


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def embed(texts, tokenizer, session, batch_size=24):
    output = []
    input_names = {entry.name for entry in session.get_inputs()}
    for start in range(0, len(texts), batch_size):
        enc = tokenizer.encode_batch(texts[start : start + batch_size])
        mask = np.array([row.attention_mask for row in enc], dtype=np.int64)
        feeds = {
            "input_ids": np.array([row.ids for row in enc], dtype=np.int64),
            "attention_mask": mask,
            "token_type_ids": np.array([row.type_ids for row in enc], dtype=np.int64),
        }
        states = session.run(None, {k: feeds[k] for k in input_names})[0]
        pooled = (states * mask[:, :, None]).sum(axis=1) / mask.sum(axis=1)[:, None]
        output.append(
            pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)
        )
    return np.vstack(output)


def unique_order(ranked_pairs):
    """Keep the highest-ranking chunk from each distinct source."""
    found = {}
    for source_id, score in ranked_pairs:
        if source_id not in found:
            found[source_id] = float(score)
    return list(found.items())


def score_order(scores, chunk_ids, positive_only=False):
    ranked = np.argsort(-scores, kind="stable")
    return unique_order(
        (chunk_ids[i], scores[i]) for i in ranked if not positive_only or scores[i] > 0
    )


def rrf_order(lexical_order, dense_order):
    scores = {}
    for order in (lexical_order, dense_order):
        for position, (source_id, _) in enumerate(order, 1):
            scores[source_id] = scores.get(source_id, 0.0) + 1.0 / (RRF_K + position)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def run(args):
    corpus = read_records(args.corpus)
    questions = read_records(args.questions)
    if not 50 <= len(corpus) <= 100:
        raise ValueError("Expected 50–100 distinct source documents")
    source_by_url = {row["url"]: row["id"] for row in corpus}
    catalog = {row["id"]: row for row in corpus}
    if len(source_by_url) != len(corpus) or len(catalog) != len(corpus):
        raise ValueError("Duplicate source URL or ID")
    if any(
        case["gold"] is not None and case["gold"] not in catalog for case in questions
    ):
        raise ValueError("Question references missing source")
    if len({case["question"] for case in questions}) != len(questions):
        raise ValueError("Duplicate questions")
    settings = Settings(use_llm=False)
    docs = [
        Document(
            title=row["title"],
            source=row["url"],
            doc_type="text",
            sections=[Section(heading="Source text", text=row["text"])],
        )
        for row in corpus
    ]
    chunks = chunk_documents(
        docs, max_chars=settings.chunk_chars, overlap_chars=settings.chunk_overlap
    )
    chunk_ids = [source_by_url[c.source] for c in chunks]
    passages = [f"{c.title}\n{c.text}" for c in chunks]
    query_texts = [row["question"] for row in questions]

    lexical = TfidfVectorizer(
        stop_words="english", ngram_range=(1, 2), sublinear_tf=True
    )
    term_matrix = lexical.fit_transform(passages)
    lexical_scores = (lexical.transform(query_texts) @ term_matrix.T).toarray()

    tokenizer_file = download(TOKENIZER_FILE, args.model_cache)
    model_file = download(MODEL_FILE, args.model_cache)
    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    tokenizer.enable_truncation(max_length=256)
    tokenizer.enable_padding()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(model_file), sess_options=options, providers=["CPUExecutionProvider"]
    )
    passage_embeddings = embed(passages, tokenizer, session)
    dense_scores = embed(query_texts, tokenizer, session) @ passage_embeddings.T

    original = HybridRetriever(chunks)
    answerer = RAGAssistant(original, settings=settings)
    rows = []
    for i, case in enumerate(questions):
        question, gold = case["question"], case["gold"]
        word_order = score_order(lexical_scores[i], chunk_ids, positive_only=True)
        dense_order = score_order(dense_scores[i], chunk_ids)
        all_original = original.search(question, top_k=len(chunks))
        existing_order = unique_order(
            (source_by_url[r.chunk.source], r.score) for r in all_original
        )
        rankings = {
            "lexical_tfidf": word_order,
            "dense_minilm": dense_order,
            "hybrid_rrf": rrf_order(word_order, dense_order),
            "existing_repo_hybrid": existing_order,
        }
        answer = answerer.ask(question)
        row = {
            "id": case.get("id", f"q{i + 1:02d}"),
            "question": question,
            "kind": case.get("kind"),
            "expected_source": gold,
            "expected_source_url": catalog[gold]["url"] if gold else None,
            "retrieval": {
                name: {
                    "rank": next(
                        (
                            rank
                            for rank, (sid, _) in enumerate(pairs, 1)
                            if gold and sid == gold
                        ),
                        None,
                    ),
                    "top5": [
                        {
                            "id": sid,
                            "source": catalog[sid]["url"],
                            "score": round(score, 6),
                        }
                        for sid, score in pairs[:5]
                    ],
                }
                for name, pairs in rankings.items()
            },
            "existing_answerer": {
                "refused": answer.refused,
                "expected_source_cited": (
                    any(
                        c.get("source") == catalog[gold]["url"]
                        for c in answer.citations
                    )
                    if gold
                    else None
                ),
                "cited_source_urls": list(
                    dict.fromkeys(
                        c["source"] for c in answer.citations if c.get("source")
                    )
                ),
                "answer_length_chars": len(answer.text),
            },
        }
        rows.append(row)

    answerable = [r for r in rows if r["expected_source"]]
    unsupported = [r for r in rows if not r["expected_source"]]
    if not answerable or not unsupported:
        raise ValueError("Expected both answerable and unsupported examples")
    metrics = {}
    for name in METHODS:
        ranks = [r["retrieval"][name]["rank"] for r in answerable]
        metrics[name] = dict(
            hit_at_1=sum(v == 1 for v in ranks),
            hit_at_5=sum(v is not None and v <= 5 for v in ranks),
            mrr_at_10=round(sum(1 / v for v in ranks if v and v <= 10) / len(ranks), 4),
        )
    return {
        "corpus_sha256": digest(args.corpus),
        "questions_sha256": digest(args.questions),
        "documents": len(corpus),
        "chunks": len(chunks),
        "answerable": len(answerable),
        "unsupported": len(unsupported),
        "embedding_dimensions": passage_embeddings.shape[1],
        "model": MODEL,
        "revision": REVISION,
        "model_file": MODEL_FILE,
        "model_sha256": digest(model_file),
        "tokenizer_sha256": digest(tokenizer_file),
        "rrf_constant": RRF_K,
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("numpy", "onnxruntime", "scikit-learn", "tokenizers")
        },
        "source_rank_metrics": metrics,
        "existing_answerer": {
            "expected_source_cited": sum(
                r["existing_answerer"]["expected_source_cited"] for r in answerable
            ),
            "false_refusals": sum(
                r["existing_answerer"]["refused"] for r in answerable
            ),
            "correct_refusals": sum(
                r["existing_answerer"]["refused"] for r in unsupported
            ),
        },
        "cases": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=HERE / "corpus.jsonl")
    parser.add_argument("--questions", type=Path, default=HERE / "questions.jsonl")
    parser.add_argument(
        "--model-cache",
        type=Path,
        default=Path.home() / ".cache/pep-embedding-benchmark",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {key: val for key, val in result.items() if key != "cases"}, indent=2
        )
    )
