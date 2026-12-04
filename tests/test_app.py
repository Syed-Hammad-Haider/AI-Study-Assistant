"""Startup message and timestamps."""
from datetime import timezone

import app as app_module
from models import Document, db, utc_now


def test_startup_message_warns_when_the_key_is_missing(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_your_key_here")
    msg = app_module.startup_message()
    assert "GROQ_API_KEY is not set" in msg and "http://127.0.0.1:5000" in msg


def test_startup_message_never_prints_the_key(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_SECRETSECRET123")
    msg = app_module.startup_message()
    assert "key loaded" in msg and "SECRET" not in msg and "gsk_" not in msg


def test_timestamps_are_timezone_aware_utc(client):
    assert utc_now().tzinfo is timezone.utc
    with client.application.app_context():
        doc = Document(title="t", filename="t.txt", raw_text="x")
        db.session.add(doc)
        db.session.commit()
        assert doc.created_at is not None
