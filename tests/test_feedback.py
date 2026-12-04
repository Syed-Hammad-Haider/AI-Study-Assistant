"""Friendly error messages, error pages and empty states."""
import io

import httpx
import openai
import pytest

import friendly_errors as fe
import routes
from models import Document, db
from study import features, llm
from tests.fakes import fake_llm


def api_error(cls, status):
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    return cls("raw provider detail", response=httpx.Response(status, request=request), body=None)


def raising_llm(exc):
    def boom(kwargs):
        raise exc
    return fake_llm(boom)


@pytest.mark.parametrize("exc, expected", [
    (api_error(openai.RateLimitError, 429), fe.RATE_LIMIT),
    (api_error(openai.AuthenticationError, 401), fe.BAD_KEY),
    (api_error(openai.NotFoundError, 404), fe.BAD_MODEL),
    (api_error(openai.InternalServerError, 503), fe.SERVER_DOWN),
    (openai.APIConnectionError(request=httpx.Request("POST", "https://x")), fe.OFFLINE),
    (openai.APITimeoutError(request=httpx.Request("POST", "https://x")), fe.OFFLINE),
    (RuntimeError("GROQ_API_KEY is not set. Put it in your .env file"), fe.NO_KEY),
    (RuntimeError("The AI returned an invalid quiz twice. Please try again."),
     "The AI returned an invalid quiz twice. Please try again."),
    (ValueError("Traceback (most recent call last) ..."), fe.GENERIC),
])
def test_exceptions_become_friendly_messages(exc, expected):
    assert fe.friendly_message(exc) == expected


def add_doc(app, text="TCP uses a three-way handshake with SYN and ACK. " * 5):
    with app.app_context():
        doc = Document(title="Networking", filename="n.txt", raw_text=text, num_pages=1)
        db.session.add(doc)
        db.session.commit()
        return doc.id


def test_ask_rate_limit_returns_a_friendly_json_error(client, monkeypatch):
    doc_id = add_doc(client.application)
    monkeypatch.setattr(routes, "doc_chunks", lambda _id: [{"id": 1, "doc_id": doc_id, "page": 1, "text": "TCP SYN ACK"}])
    monkeypatch.setattr(llm, "_client", raising_llm(api_error(openai.RateLimitError, 429)))
    r = client.post(f"/ask/{doc_id}", json={"question": "How does TCP connect?"})
    assert r.status_code == 503 and r.get_json() == {"error": fe.RATE_LIMIT}


def test_ask_keeps_the_not_found_answer(client, monkeypatch):
    doc_id = add_doc(client.application)
    monkeypatch.setattr(routes, "doc_chunks", lambda _id: [{"id": 1, "doc_id": doc_id, "page": 1, "text": "TCP SYN ACK"}])
    monkeypatch.setattr(llm, "_client", fake_llm({"answer": "BGP routes between networks.", "citations": []}))
    data = client.post(f"/ask/{doc_id}", json={"question": "What is BGP?"}).get_json()
    assert data["answer"] == features.NOT_FOUND == "I couldn't find this in your notes."
    assert data["pages"] == []


def test_ask_rejects_empty_or_non_json_questions(client):
    doc_id = add_doc(client.application)
    assert client.post(f"/ask/{doc_id}", json={"question": "  "}).status_code == 400
    assert client.post(f"/ask/{doc_id}", data="question").status_code == 400
    assert client.post("/ask/999", json={"question": "hi"}).get_json() == {"error": "That document no longer exists."}


@pytest.mark.parametrize("path", ["summary", "flashcards", "quiz"])
def test_ai_pages_show_a_friendly_error_without_internals(client, monkeypatch, path):
    doc_id = add_doc(client.application)
    monkeypatch.setattr(llm, "_client", raising_llm(api_error(openai.RateLimitError, 429)))
    r = client.post(f"/{path}/{doc_id}", data={"difficulty": "easy", "num_questions": "3"})
    page = r.get_data(as_text=True)
    assert r.status_code == 503 and "The AI is busy, please try again in a minute." in page
    assert "raw provider detail" not in page and "Traceback" not in page


def test_missing_page_and_large_upload_get_friendly_pages(client):
    r = client.get("/document/999")
    assert r.status_code == 404 and "Page not found" in r.get_data(as_text=True)
    client.application.config["MAX_CONTENT_LENGTH"] = 1024
    r = client.post("/upload", data={"file": (io.BytesIO(b"x" * 5000), "big.txt")}, content_type="multipart/form-data")
    assert r.status_code == 413 and "larger than 16 MB" in r.get_data(as_text=True)


def test_upload_errors_use_the_friendly_page(client):
    r = client.post("/upload", data={"pasted_text": "too short"})
    assert r.status_code == 400 and "Not enough text" in r.get_data(as_text=True)
    r = client.post("/upload", data={"file": (io.BytesIO(b"x"), "slides.pptx")}, content_type="multipart/form-data")
    assert r.status_code == 400 and "Only PDF and TXT files" in r.get_data(as_text=True)


def test_empty_states_and_safe_controls_are_shown(client):
    home = client.get("/").get_data(as_text=True)
    assert "No documents yet" in home and 'data-busy=' in home
    doc_id = add_doc(client.application)
    page = client.get(f"/document/{doc_id}").get_data(as_text=True)
    assert "No quizzes yet" in page
    assert 'id="deleteModal"' in page and 'id="askForm"' in page and 'id="copyBtn"' in page
    assert page.count("data-busy=") >= 4      # summary, flashcards, quiz, delete
