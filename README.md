# 🔎 Offline Document Search with Citations

Ask questions over documents — policies, handbooks, manuals,
playbooks — and get **citation-grounded answers** (including PDF page
numbers), **refusals when the sources are silent**, follow-up handling,
feedback collection, and an **admin failed-questions queue**. It runs
**fully offline with no API key** by default; a hosted LLM is an optional
synthesis layer, never a requirement.

> ⚠️ The bundled company (“Northwind Labs”), its policies and every number
> in the sample documents are **synthetic** and labelled as such in each
> file. Evaluation numbers below are real measurements from running the
> included eval harness on that synthetic corpus.

## Try one answer and one refusal

```bash
pip install -r requirements-dev.txt
python scripts/make_sample_pdf.py
PYTHONPATH=src streamlit run app/streamlit_app.py
```

Ask “Where is the assembly point during a fire evacuation?” and check the cited page. Then ask “What is the CEO's salary?” and check that it declines to answer. No API key is needed. The bundled evaluation correctly declined **5 of 6** unanswerable questions on synthetic documents; a question about the current stock price can still incorrectly match the stock-options policy.

![Architecture](reports/figures/architecture.svg)

## 🌏 Regional real-world use cases

Designed for document-heavy organisations in **Sri Lanka and India** (and
similar settings across the Middle East and Singapore), for example:

- **Sri Lanka:** bank, hospital or government staff searching policy and
  procedure documents, where answers must cite the exact source page.
- **India:** insurance, banking and public-sector teams searching circulars,
  manuals and FAQs instead of escalating every question to a specialist.
- **Middle East / Singapore:** multilingual back offices that need grounded
  answers over internal handbooks with an audit-friendly refusal behaviour.

**Adaptation notes:** the bundled corpus is synthetic English text. A real
deployment would add Sinhala/Tamil/Hindi (or Arabic) documents and queries,
language-aware tokenisation and synonym lists, and dense semantic embeddings
for cross-language retrieval; document access controls and local
data-residency requirements would need checking before indexing real files.
No real regional data was used in this project.

## ✨ What it does

- 📥 **Ingests** PDF (page-aware), Markdown, TXT and web URLs
- ✂️ **Chunks** sentence-aware with overlap; chunks never cross a
  section/page boundary, so citations stay exact
- 🔎 **Sparse lexical retrieval**: BM25 keyword search + TF-IDF vector search
  (word unigrams/bigrams + character n-grams), synonym expansion
  (PTO → leave, WFH → remote), light stemming, then feature **reranking**
  (coverage, phrase, title/section and numeric match)
- 💬 **Cited answers**: extractive by default — every sentence copied from
  a retrieved passage with its citation, e.g.
  `[Workplace Safety Manual, p. 2]`
- 🚫 **Refusal when sources are silent**, using retrieval score,
  IDF-weighted coverage and unknown-term detection — no guessing
- 🔁 **Follow-ups** rewritten using chat history before retrieval
- 👍👎 **Feedback logging** + admin view of failed/refused questions
- 🖥️ **Streamlit chat UI**, ⚡ **FastAPI API**, and a CLI — one shared
  core package (`src/enterprise_rag/`), standard library only

## 🏗️ Architecture

```mermaid
flowchart LR
    A[Documents<br/>PDF · MD · TXT · Web] --> B[Ingest + chunk<br/>section / page metadata]
    B --> C[Sparse lexical retrieval<br/>BM25 + TF-IDF + reranking]
    C --> D[Cited answer<br/>extractive offline<br/>or optional LLM]
    C --> E[Refusal<br/>when sources are silent]
    D --> F[Feedback + admin queue<br/>failed questions]
    E --> F
```

## 🚀 Quick start

```bash
pip install -r requirements-dev.txt
python scripts/make_sample_pdf.py   # generate the synthetic sample PDF manual

# Chat UI
PYTHONPATH=src streamlit run app/streamlit_app.py

# API (interactive docs at http://localhost:8000/docs)
PYTHONPATH=src uvicorn api.main:app --port 8000

# CLI
PYTHONPATH=src python scripts/ask.py "How much PTO do I get?"
PYTHONPATH=src python scripts/ask.py "Where is the assembly point during a fire evacuation?"
PYTHONPATH=src python scripts/ask.py "What is the CEO's salary?"   # refuses, by design
```

Try in the UI: *“How many WFH days am I allowed each week?”*, then the
follow-up *“And how many of those can I carry into next year?”* after an
annual-leave question. Upload your own PDF/MD/TXT or paste a URL in the
sidebar to index it live.

### Optional hosted LLM

Copy `.env.example` to `.env` (or export the variables) and set
`RAG_USE_LLM=1` plus `LLM_API_KEY` for any OpenAI-compatible endpoint.
The LLM only rephrases the same retrieved passages under a strict
grounding prompt; any failure falls back to the extractive answer.

## Larger retrieval benchmark

On 100 distinct public Python PEPs, the pretrained MiniLM baseline ranked the expected source first for **68 of 78** answerable questions, compared with **63 of 78** for the existing hybrid search. These were AI-written questions; a correct source match is not a correct answer. The experiment did not change the app's default retriever or refusal checks. [See the comparison, failures, and reproducible code](eval/pep/BENCHMARK.md).

## Public-document pilot

In a separate pilot on official U.S. National Archives transcripts, the search found the expected section in the first five results for **39 of 40** answerable questions. The assistant cited that section for **31 of 40**, declined **9 of 10** unsupported questions, and incorrectly declined **7 of 40** answerable questions. The 50 questions were AI-written for this pilot, not supplied by independent humans; section matches do not guarantee correct answers.

[Read the baseline comparison, five failures, and reproduction steps](eval/PUBLIC_DOCUMENTS_PILOT.md).

## 📊 Evaluation on the bundled synthetic documents

30 golden questions (24 answerable, including colloquial paraphrases;
6 deliberately unanswerable) over 8 synthetic documents / 39 chunks.
Definitions live in `eval/run_eval.py` — note that “faithfulness” here is
an honestly-labelled **keyword-coverage proxy**, not human judging.

| Metric | Result |
|---|---:|
| Recall@5 | **100.0%** |
| Citation accuracy | **100.0%** |
| Answer keyword coverage (faithfulness proxy) | **100.0%** |
| Citation coverage (sentences with a citation) | **100.0%** |
| Refusal accuracy (unanswerable) | **83.3%** (5/6) |
| False refusal rate | **0.0%** |
| Latency mean / p50 / p95 | **1.41 / 1.45 / 1.94 ms** |
| Cost per query | **$0.00** (offline, no API calls) |

![Metrics](reports/figures/metrics_summary.svg)
![Latency](reports/figures/latency_distribution.svg)
![Recall by category and chunk size](reports/figures/recall_by_category_and_chunk_size.svg)

**Honesty note:** 100% recall on 24 questions over 8 short, clean
documents shows how the pipeline behaved on that test, not that it would score 100%
on a real 10,000-page wiki. The interesting behaviour is refusal:
evaluation found and fixed (1) confident answers to unanswerable
questions (“CEO's salary” → retirement text) via unknown-term detection,
and (2) false refusals on natural wording (“How much PTO…?”) via
synonym-aware coverage — citation accuracy went 87.5% → 100% and false
refusals 12.5% → 0%. One failure remains by design honesty: “current
stock **price**” still matches stock-**options** text (hence 83.3%
refusal accuracy); the principled fix is semantic embeddings + an
answerability classifier, not a blocklist. Full analysis:
[`reports/REPORT.md`](reports/REPORT.md) (the PDF version is generated by `reports/generate_report.py`).

## ✅ Tests & evaluation commands

```bash
pip install -r requirements-dev.txt
PYTHONPATH=src:. python -m pytest -q        # 18 tests
PYTHONPATH=src python eval/run_eval.py      # writes eval/results.json + .csv
python reports/make_svg_figures.py          # regenerates README graphs (SVG)
python reports/make_figures.py              # regenerates PNG charts from results
python reports/generate_report.py           # regenerates the PDF report
PYTHONPATH=src python scripts/build_index.py
PYTHONPATH=src python scripts/admin_report.py
```

Tests cover chunking boundaries/metadata, PDF page citations, retrieval,
grounded answers, refusal, synonym questions, follow-ups, feedback/admin
logging, and API health/ask/admin endpoints.

## 🐳 Docker

```bash
docker build -t enterprise-rag .
docker run -p 8000:8000 enterprise-rag          # API
docker run -p 8501:8501 enterprise-rag streamlit run app/streamlit_app.py --server.address 0.0.0.0
```

## 📁 Repository structure

```text
.
├── app/streamlit_app.py          # chat UI + admin tab
├── api/main.py                   # FastAPI service
├── src/enterprise_rag/           # core package (stdlib only)
│   ├── ingestion.py              # PDF / MD / TXT / web
│   ├── chunking.py               # sentence-aware chunks + metadata
│   ├── retrieval.py              # BM25 + TF-IDF sparse lexical retrieval + reranking
│   ├── assistant.py              # cited answers, refusal, follow-ups, LLM hook
│   ├── feedback.py               # feedback + failed-question admin store
│   ├── config.py  ·  text.py
├── data/sample_docs/             # 8 synthetic enterprise documents
├── eval/                         # golden questions, runner, results
├── reports/                      # REPORT.md, SVG/PNG figures, generators
├── .github/workflows/ci.yml      # tests + evaluation on every push/PR
├── scripts/                      # ask / build_index / admin_report CLIs
├── tests/                        # 18 pytest tests
├── Dockerfile · .env.example · requirements*.txt
└── README.md
```

## 🎯 Portfolio proof checklist

- [x] Runnable end-to-end with no API key (UI, API, CLI)
- [x] Real evaluation harness with a golden set incl. unanswerable questions
- [x] Failure analysis with before/after numbers (report §6)
- [x] Architecture diagram + measured-results charts
- [x] 18 automated tests; Dockerfile; pinned requirements; GitHub Actions CI
- [x] Separate GitHub repository with CI (tests + evaluation on push)
- [ ] Add screenshots/GIF of the UI
- [ ] Deploy a live demo (Streamlit Community Cloud / Hugging Face Spaces)
- [ ] Swap TF-IDF vectors for sentence-transformers + FAISS and re-run eval
- [ ] Mine real employee-style questions and add human faithfulness review

## ⚠️ Limitations

TF-IDF + character n-grams are not neural embeddings; extractive answers
are faithful but terse; the golden set is small and authored with the
corpus; in-memory index/JSONL logs are demo-scale (production needs a
vector DB, auth, per-document ACLs and PII handling). No live deployment
is claimed for this deliverable.

## 📄 License

MIT — see [LICENSE](LICENSE).
