import pytest

from enterprise_rag import FeedbackStore, build_assistant


@pytest.fixture(scope="module")
def assistant():
    return build_assistant(with_feedback=False)


def test_retrieval_finds_expected_document(assistant):
    results = assistant.retriever.search(
        "How many days of annual leave do employees get?", top_k=5
    )
    assert results
    assert results[0].chunk.title == "Employee Handbook"
    assert results[0].score >= results[-1].score


def test_answer_is_cited_and_grounded(assistant):
    answer = assistant.ask(
        "How many days of paid annual leave do full-time employees receive?",
        log_failures=False,
    )
    assert not answer.refused
    assert "24 days" in answer.text
    assert "[Employee Handbook" in answer.text
    assert answer.citations
    # Every bullet sentence carries a citation.
    for line in answer.text.splitlines():
        if line.strip().startswith("- "):
            assert "[" in line and "]" in line


def test_pdf_answer_cites_page_number(assistant):
    answer = assistant.ask(
        "Where is the assembly point during a fire evacuation?",
        log_failures=False,
    )
    assert not answer.refused
    assert "north parking" in answer.text.lower()
    assert "Workplace Safety Manual, p. 2" in answer.text


def test_refusal_when_sources_are_silent(assistant):
    for question in [
        "What is the CEO's annual salary?",
        "What is the address of the Tokyo office?",
        "Who won the office cricket tournament last year?",
    ]:
        answer = assistant.ask(question, log_failures=False)
        assert answer.refused, question
        assert answer.citations == []


def test_synonym_question_is_answered(assistant):
    answer = assistant.ask(
        "How much PTO do full-time staff get every year?", log_failures=False
    )
    assert not answer.refused
    assert "24 days" in answer.text


def test_followup_uses_history(assistant):
    history = [
        {
            "role": "user",
            "content": "How many days of paid annual leave do employees receive?",
        },
        {"role": "assistant", "content": "24 days [Employee Handbook]"},
    ]
    answer = assistant.ask(
        "And how many of those can I carry into next year?",
        history=history,
        log_failures=False,
    )
    assert "annual" in answer.expanded_query.lower()
    assert not answer.refused
    assert "8 days" in answer.text


def test_feedback_and_failed_question_logging(tmp_path):
    store = FeedbackStore(tmp_path)
    store.log_feedback(
        question="q1", answer="a1", rating="up", citations=["Doc"]
    )
    store.log_feedback(
        question="q2", answer="a2", rating="down", citations=[]
    )
    store.log_failed(question="q3", reason="refused_no_source", best_score=0.1)
    summary = store.admin_summary()
    assert summary["thumbs_up"] == 1
    assert summary["thumbs_down"] == 1
    assert summary["satisfaction_rate"] == 0.5
    # thumbs-down + explicit refusal both appear in the admin queue
    assert summary["failed_total"] == 2
    assert summary["failed_by_reason"]["negative_feedback"] == 1


def test_llm_disabled_by_default(assistant):
    assert assistant.settings.use_llm is False
    answer = assistant.ask(
        "What is the hotel spending cap in tier 1 cities?", log_failures=False
    )
    assert answer.mode == "extractive"
