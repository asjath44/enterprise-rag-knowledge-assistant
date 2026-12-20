import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from api.main import app  # noqa: E402

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["documents"] >= 8
    assert body["chunks"] > 0


def test_documents_lists_pdf_with_pages():
    response = client.get("/documents")
    assert response.status_code == 200
    docs = {d["title"]: d for d in response.json()["documents"]}
    assert docs["Workplace Safety Manual"]["pages"] == [1, 2, 3]


def test_ask_returns_cited_answer():
    response = client.post(
        "/ask",
        json={"question": "How often are fire drills held?"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["refused"] is False
    assert "quarter" in body["answer"].lower()
    assert body["citations"]


def test_ask_refuses_unanswerable():
    response = client.post(
        "/ask",
        json={"question": "What is the address of the Tokyo office?"},
    )
    assert response.status_code == 200
    assert response.json()["refused"] is True


def test_admin_endpoints_respond():
    assert client.get("/admin/summary").status_code == 200
    assert client.get("/admin/failed-questions").status_code == 200
