"""Streamlit chat UI for the Enterprise RAG Knowledge Assistant.

Run from the project root:
    PYTHONPATH=src streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import streamlit as st  # noqa: E402

from enterprise_rag import Settings, build_assistant  # noqa: E402
from enterprise_rag.chunking import chunk_document  # noqa: E402
from enterprise_rag.ingestion import load_document, load_url  # noqa: E402
from enterprise_rag.retrieval import HybridRetriever  # noqa: E402

st.set_page_config(
    page_title="Enterprise RAG Knowledge Assistant",
    page_icon="🧭",
    layout="wide",
)

CUSTOM_CSS = """
<style>
.block-container {max-width: 980px; padding-top: 2rem;}
.hero {
  background: linear-gradient(120deg, #0f2a5c 0%, #155e9c 55%, #0e9f8a 100%);
  color: white; border-radius: 18px; padding: 26px 30px; margin-bottom: 18px;
}
.hero h1 {color: white; margin: 0 0 6px 0; font-size: 1.9rem;}
.hero p {margin: 0; opacity: .92;}
.citation-chip {
  display: inline-block; background: #e8f1fb; color: #0f2a5c;
  border: 1px solid #bcd4f2; border-radius: 999px;
  padding: 2px 10px; margin: 2px 4px 2px 0; font-size: .82rem;
}
.refusal {background: #fff4e5; border-left: 4px solid #e8a13a;
  padding: 10px 14px; border-radius: 8px;}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Indexing the knowledge base…")
def get_assistant():
    return build_assistant(settings=Settings.from_env())


assistant = get_assistant()

st.markdown(
    """
    <div class="hero">
      <h1>🧭 Enterprise RAG Knowledge Assistant</h1>
      <p>Ask about policies, manuals and playbooks. Every answer is grounded
      in retrieved passages and cited — and the assistant refuses when the
      sources are silent. Runs fully offline, no API key needed.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Knowledge base")
    docs: dict[str, int] = {}
    for chunk in assistant.retriever.chunks:
        docs[chunk.title] = docs.get(chunk.title, 0) + 1
    for title, count in sorted(docs.items()):
        st.write(f"📄 **{title}** · {count} chunks")
    st.caption(
        f"{len(docs)} documents · {len(assistant.retriever.chunks)} chunks indexed. "
        "Sample documents are synthetic (fictional company)."
    )

    st.divider()
    st.subheader("Add a document")
    uploaded = st.file_uploader(
        "Upload PDF, Markdown or TXT", type=["pdf", "md", "markdown", "txt"]
    )
    if uploaded is not None and st.button("Index uploaded file"):
        suffix = Path(uploaded.name).suffix
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded.getbuffer())
            tmp_path = Path(tmp.name)
        try:
            doc = load_document(tmp_path)
            doc.title = Path(uploaded.name).stem.replace("_", " ").title()
            new_chunks = chunk_document(doc)
            existing = [
                c for c in assistant.retriever.chunks if c.doc_id != doc.doc_id
            ]
            assistant.retriever = HybridRetriever(existing + new_chunks)
            st.success(f"Indexed “{doc.title}” ({len(new_chunks)} chunks).")
            st.rerun()
        except Exception as exc:
            st.error(f"Could not index file: {exc}")

    url = st.text_input("…or ingest a web page URL")
    if url and st.button("Index URL"):
        try:
            doc = load_url(url)
            new_chunks = chunk_document(doc)
            existing = [
                c for c in assistant.retriever.chunks if c.doc_id != doc.doc_id
            ]
            assistant.retriever = HybridRetriever(existing + new_chunks)
            st.success(f"Indexed “{doc.title}” ({len(new_chunks)} chunks).")
            st.rerun()
        except Exception as exc:
            st.error(f"Could not ingest URL: {exc}")

    st.divider()
    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.rerun()

# ------------------------------------------------------------------- tabs
chat_tab, admin_tab, how_tab = st.tabs(["💬 Ask", "🛠 Admin", "ℹ️ How it works"])

with chat_tab:
    if "messages" not in st.session_state:
        st.session_state.messages = []

    examples = [
        "How much PTO do full-time staff get every year?",
        "What happens after five failed login attempts?",
        "Where is the assembly point during a fire evacuation?",
        "What is the NovaDesk API rate limit on the Enterprise plan?",
    ]
    cols = st.columns(len(examples))
    for col, example in zip(cols, examples):
        if col.button(example, use_container_width=True):
            st.session_state.pending_question = example

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            for citation in message.get("citations", []):
                st.markdown(
                    f'<span class="citation-chip">📎 {citation}</span>',
                    unsafe_allow_html=True,
                )

    question = st.chat_input("Ask about a policy, manual or playbook…")
    if not question and st.session_state.get("pending_question"):
        question = st.session_state.pop("pending_question")

    if question:
        history = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state.messages
        ]
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        answer = assistant.ask(question, history=history)
        citation_labels = [c["citation"] for c in answer.citations]
        with st.chat_message("assistant"):
            if answer.refused:
                st.markdown(
                    f'<div class="refusal">{answer.text}</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(answer.text)
                for label in citation_labels:
                    st.markdown(
                        f'<span class="citation-chip">📎 {label}</span>',
                        unsafe_allow_html=True,
                    )
            st.caption(
                f"confidence {answer.confidence:.2f} · "
                f"{answer.latency_ms:.0f} ms · mode: {answer.mode}"
            )
            with st.expander("Retrieved passages (debug)"):
                for hit in answer.retrieved:
                    st.markdown(
                        f"**{hit['citation']}** · score {hit['score']:.3f} "
                        f"(BM25 {hit['bm25_score']:.3f}, vector "
                        f"{hit['vector_score']:.3f}, coverage {hit['coverage']:.2f})"
                    )
                    st.write(hit["text"])
            feedback_cols = st.columns(2)
            if feedback_cols[0].button("👍 Helpful", key=f"up-{len(st.session_state.messages)}"):
                assistant.feedback_store.log_feedback(
                    question=question, answer=answer.text,
                    rating="up", citations=citation_labels,
                )
                st.success("Thanks — feedback recorded.")
            if feedback_cols[1].button("👎 Not helpful", key=f"down-{len(st.session_state.messages)}"):
                assistant.feedback_store.log_feedback(
                    question=question, answer=answer.text,
                    rating="down", citations=citation_labels,
                )
                st.warning("Recorded — this question goes to the admin queue.")

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer.text,
                "citations": citation_labels,
            }
        )

with admin_tab:
    st.subheader("Failed questions & feedback")
    st.caption(
        "Refusals and thumbs-down answers land here so document owners can "
        "close knowledge gaps instead of guessing what employees need."
    )
    summary = assistant.feedback_store.admin_summary()
    metric_cols = st.columns(4)
    metric_cols[0].metric("Failed questions", summary["failed_total"])
    metric_cols[1].metric("Thumbs up", summary["thumbs_up"])
    metric_cols[2].metric("Thumbs down", summary["thumbs_down"])
    satisfaction = summary["satisfaction_rate"]
    metric_cols[3].metric(
        "Satisfaction", "—" if satisfaction is None else f"{satisfaction:.0%}"
    )
    if summary["failed_by_reason"]:
        st.write("**By reason:**", summary["failed_by_reason"])
    failed = summary["recent_failed_questions"]
    if failed:
        st.dataframe(
            [
                {
                    "time": row.get("timestamp", ""),
                    "question": row.get("question", ""),
                    "reason": row.get("reason", ""),
                    "best_score": row.get("best_score"),
                }
                for row in failed
            ],
            use_container_width=True,
        )
    else:
        st.info("No failed questions yet. Ask something the docs don't cover!")

with how_tab:
    st.markdown(
        """
        ### Pipeline
        1. **Ingest** Markdown, TXT, PDF (page-aware) or a web URL.
        2. **Chunk** sentence-aware with overlap; chunks never cross a
           section/page boundary, so citations stay exact.
        3. **Retrieve** with a hybrid of BM25 keyword search and TF-IDF
           vector search (word + character n-grams), then **rerank** with
           coverage, phrase and title-match features.
        4. **Answer** extractively from the top passages — every sentence
           carries its citation. No API key, no hallucinated facts.
        5. **Refuse** when coverage is too low, and log the question for
           admins. Optional hosted-LLM synthesis can be enabled via
           environment variables (see `.env.example`).
        """
    )
