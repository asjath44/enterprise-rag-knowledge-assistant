# Project 1 Report — Enterprise RAG Knowledge Assistant

> **Portfolio project for AI/ML Engineer intern/fresher roles.** The bundled
> company, policies and documents are synthetic and labelled as such. Every
> metric in this report was measured by running the included evaluation
> harness on that corpus — nothing is copied from a tutorial or claimed
> without a reproducible command.

![Architecture](figures/architecture.svg)

## 1. Problem and users

Employees waste time searching handbooks, policies, manuals and playbooks,
and generic chatbots answer without showing evidence. This project builds
the system top companies are actually deploying internally: a question-
answering assistant over enterprise documents that

- answers only from retrieved source passages,
- cites the exact document (and PDF page) behind every sentence,
- refuses when the knowledge base is silent instead of guessing,
- handles follow-up questions, and
- logs feedback and failed questions so the knowledge base improves.

Primary users: employees asking policy/process questions; admins reviewing
which questions failed and why.

## 2. What was built

| Layer | Implementation |
|---|---|
| Ingestion | PDF (page-aware), Markdown, TXT and web URLs (`src/enterprise_rag/ingestion.py`) |
| Chunking | Sentence-aware chunks with overlap; chunks never cross a section/page boundary, preserving citation exactness |
| Retrieval | Hybrid BM25 keyword search + TF-IDF vector search (word unigrams/bigrams + character n-grams), synonym expansion (PTO → leave, WFH → remote), light stemming, feature reranking (coverage, phrase, title/section, numeric match) |
| Answering | Extractive, per-sentence cited answers by default; optional hosted LLM (OpenAI-compatible) only rephrases the same passages under a grounding prompt, with extractive fallback |
| Safety behaviour | Refusal-when-silent via retrieval score, IDF-weighted coverage and unknown-term detection |
| Conversation | Follow-up rewriting from chat history before retrieval |
| Feedback/admin | Thumbs feedback logging + failed/refused-question queue with an admin view |
| Interfaces | Streamlit chat UI with admin tab and live upload/URL indexing; FastAPI API (`/health`, `/documents`, `/ask`, `/feedback`, `/admin/*`, `/ingest/url`); CLI scripts |
| Engineering | Standard-library-only core, 18 pytest tests, Dockerfile, pinned requirements, GitHub Actions CI |

The system runs **fully offline with no API key**, so it can be demoed
anywhere and costs $0 per query in its default mode.

## 3. Data

Eight synthetic enterprise documents (employee handbook, HR benefits FAQ,
IT security policy, engineering runbook, support playbook, travel and
procurement policy, admin guide, and a 3-page workplace safety PDF manual)
produce 39 indexed chunks. The sample PDF is generated reproducibly by
`scripts/make_sample_pdf.py`; run it once after cloning if the PDF is not
present. Synthetic data is a deliberate, labelled choice for a portfolio
demo — the ingestion path accepts real PDFs/Markdown/URLs unchanged.

## 4. Evaluation design

- **Golden set:** 30 questions in `eval/golden_questions.jsonl` — 24
  answerable (including colloquial paraphrases such as “How much PTO do I
  get?”) and 6 deliberately unanswerable.
- **Metrics:** Recall@5, citation accuracy, answer keyword coverage (an
  honestly labelled faithfulness *proxy*, not human judging), citation
  coverage, refusal accuracy, false-refusal rate, latency and cost.
- **Reproduce:** `PYTHONPATH=src python eval/run_eval.py` writes
  `eval/results.json` and `eval/results.csv`; figures regenerate from those
  results (`reports/make_svg_figures.py`, `reports/make_figures.py`).

## 5. Measured results

| Metric | Result |
|---|---:|
| Recall@5 | **100.0%** |
| Citation accuracy | **100.0%** |
| Answer keyword coverage (faithfulness proxy) | **100.0%** |
| Citation coverage | **100.0%** |
| Refusal accuracy (unanswerable) | **83.3%** (5/6) |
| False refusal rate | **0.0%** |
| Latency mean / p50 / p95 | **1.41 / 1.45 / 1.94 ms** |
| Cost per query | **$0.00** (offline) |

![Metrics](figures/metrics_summary.svg)

![Latency](figures/latency_distribution.svg)

![Recall by category and chunk size](figures/recall_by_category_and_chunk_size.svg)

Chunk sizes 500/900/1400 were actually compared; recall and citation
accuracy were flat at 100% on this small corpus, which is reported as-is
rather than dressed up as a tuning win.

**Honesty note:** 100% recall over 24 questions and 8 short, clean
documents proves pipeline correctness, not production performance on a
10,000-page wiki. The golden set is small and authored alongside the
corpus; a production evaluation needs real employee questions, human
faithfulness review and adversarial cases.

## 6. Failure analysis — found, fixed, and one remaining

Evaluation-driven fixes, with before/after numbers:

1. **Confident answers to unanswerable questions** (“What is the CEO's
   salary?” matched retirement text). Fixed with unknown-term detection:
   if the question's key terms appear nowhere in the corpus, refuse.
2. **False refusals on natural wording** (“How much PTO…?”). Fixed with
   synonym-aware coverage. Citation accuracy rose **87.5% → 100%** and
   false refusals fell **12.5% → 0%**.
3. **Remaining honest failure:** “current stock **price**” still matches
   stock-**options** text — the single refusal miss behind 83.3%. The
   principled fix is semantic embeddings plus an answerability classifier,
   not a keyword blocklist, and that is the first item on the roadmap.

This loop — measure, inspect failures, fix the retrieval layer rather than
the prompt, re-measure — is the core engineering story of the project:
most RAG failures are retrieval failures.

## 7. Limitations and production roadmap

- TF-IDF + character n-grams are not neural embeddings. Next: sentence-
  transformers + FAISS/pgvector, then re-run the same eval harness.
- Extractive answers are faithful but terse; the optional LLM layer trades
  a little faithfulness risk for fluency and is therefore off by default.
- Demo-scale storage (in-memory index, JSONL logs). Production needs a
  vector database, authentication, per-document ACLs, PII handling,
  audit logging and index refresh pipelines.
- No live deployment is claimed. Deployment path: Streamlit Community
  Cloud / Hugging Face Spaces for the UI, containerised FastAPI for the API.
- Add screenshots/demo GIF, mine real employee-style questions, and add
  human faithfulness review before quoting quality numbers externally.

## 8. How to run

```bash
pip install -r requirements-dev.txt
python scripts/make_sample_pdf.py        # generate the sample PDF manual
PYTHONPATH=src streamlit run app/streamlit_app.py          # chat UI
PYTHONPATH=src uvicorn api.main:app --port 8000            # API + /docs
PYTHONPATH=src python scripts/ask.py "How much PTO do I get?"
PYTHONPATH=src:. python -m pytest -q                       # 18 tests
PYTHONPATH=src python eval/run_eval.py                     # measured results
python reports/make_svg_figures.py                         # README graphs
python reports/make_figures.py && python reports/generate_report.py  # PNGs + PDF report
```

## 9. Resume bullets

- Built an offline-first Enterprise RAG assistant (hybrid BM25 + TF-IDF
  retrieval, reranking, per-sentence citations incl. PDF pages,
  refusal-when-silent) with Streamlit UI, FastAPI API and CLI over a
  shared standard-library core.
- Designed a 30-question golden evaluation set (incl. unanswerable
  questions); measured 100% Recall@5 and citation accuracy, 83.3% refusal
  accuracy and ~1.4 ms mean latency at $0/query on the synthetic corpus.
- Used failure analysis to fix confident wrong answers and false refusals
  (citation accuracy 87.5% → 100%), documenting the remaining failure and
  the semantic-embedding roadmap instead of hiding it.

## 10. Interview talking points

- Why hybrid retrieval beats vector-only search for policy documents
  (exact terms, numbers, acronyms) — and where TF-IDF breaks down.
- How refusal-when-silent is decided, and why trust/citations are the
  product in enterprise RAG.
- How the golden set was built, what each metric does and does not prove,
  and the failure you found, fixed and re-measured.
- What changes at production scale: embeddings + vector DB, ACLs, auth,
  observability, feedback-driven eval growth, cost/latency budgets.
