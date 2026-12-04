"""Shared fixtures: a real Flask app on a throwaway database, with fake search and no network."""
import pytest

from tests.fakes import fake_retriever


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'test.db'}")
    import routes
    monkeypatch.setattr(routes, "retriever", fake_retriever())
    from app import create_app
    app = create_app()
    app.config.update(TESTING=True, UPLOAD_FOLDER=str(tmp_path))
    return app.test_client()
