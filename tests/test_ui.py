"""Rendered pages follow the UI rules: no emoji, shared stylesheet, document title in every header."""
import re
import unicodedata

from models import Document, Flashcard, db
from study import llm
from tests.fakes import fake_llm

ALLOWED_SYMBOLS = set("·…–—’")


def emoji_in(text):
    return sorted({unicodedata.name(c, hex(ord(c))) for c in text
                   if ord(c) > 127 and c not in ALLOWED_SYMBOLS and unicodedata.category(c) in ("So", "Sk", "Mn")})


def make_doc(app):
    with app.app_context():
        doc = Document(title="Transport Layer", filename="t.txt", raw_text="TCP and UDP. " * 20, num_pages=2)
        db.session.add(doc)
        db.session.flush()
        db.session.add(Flashcard(document_id=doc.id, term="SYN", definition="Opens a connection", page=1))
        db.session.commit()
        return doc.id


def rendered_pages(client, monkeypatch):
    doc_id = make_doc(client.application)
    summary = {"overview": "About transport.", "key_points": [{"point": "TCP is reliable", "sources": [1]}],
               "key_terms": [{"term": "UDP", "definition": "Datagrams"}]}
    quiz = {"questions": [{"question": "Which is reliable?", "options": ["TCP", "UDP", "IP", "ARP"],
                           "correct_index": 0, "explanation": "TCP retransmits", "source": 1}]}

    def reply(kwargs):
        return quiz if "multiple-choice" in kwargs["messages"][0]["content"] else summary
    monkeypatch.setattr(llm, "_client", fake_llm(reply))
    return {
        "home": client.get("/"),
        "dashboard": client.get(f"/document/{doc_id}"),
        "summary": client.post(f"/summary/{doc_id}"),
        "flashcards": client.post(f"/flashcards/{doc_id}"),
        "quiz": client.post(f"/quiz/{doc_id}", data={"num_questions": "3"}),
        "error": client.get("/document/999"),
    }


def test_pages_have_no_emoji_and_share_the_stylesheet(client, monkeypatch):
    for name, response in rendered_pages(client, monkeypatch).items():
        html = response.get_data(as_text=True)
        assert emoji_in(html) == [], name
        assert "/static/css/app.css" in html, name
    assert client.get("/static/css/app.css").status_code == 200


def test_document_pages_show_the_title_in_tab_and_breadcrumb(client, monkeypatch):
    pages = rendered_pages(client, monkeypatch)
    for name in ["dashboard", "summary", "flashcards", "quiz"]:
        html = pages[name].get_data(as_text=True)
        assert pages[name].status_code == 200, name
        assert re.search(r"<title>[^<]*Transport Layer[^<]*</title>", html), name
        assert re.search(r'class="breadcrumb-item[^"]*"[^>]*>(<a [^>]*>)?Transport Layer', html), name
