"""Quiz scoring, the score card data, quiz history and the schema upgrade."""
import types

import sqlalchemy as sa

import routes
from models import Document, QuizQuestion, QuizSession, add_missing_columns, db
from study import llm
from tests.fakes import fake_llm


def make_doc_with_questions(app, n=4, difficulty="hard", title="Notes"):
    with app.app_context():
        doc = Document(title=title, filename="notes.txt", raw_text="x" * 100, num_pages=1)
        db.session.add(doc)
        db.session.flush()
        ids = []
        for i in range(n):
            q = QuizQuestion(document_id=doc.id, question_text=f"Q{i}?", correct_index=i % 4,
                             explanation=f"because {i}", difficulty=difficulty, page=i + 1)
            q.set_options(["a", "b", "c", "d"])
            db.session.add(q)
            db.session.flush()
            ids.append(q.id)
        db.session.commit()
        return doc.id, ids


def test_score_message_depends_on_the_band():
    assert routes.score_message(100).startswith("Excellent")
    assert routes.score_message(70).startswith("Good work")
    assert routes.score_message(50).startswith("Getting there")
    assert routes.score_message(0).startswith("This topic needs more time")


def test_quiz_trend_reports_best_last_and_change():
    assert routes.quiz_trend([]) is None
    newest_first = [types.SimpleNamespace(score=s) for s in (60.0, 80.0, 40.0)]
    assert routes.quiz_trend(newest_first) == {"best": 80.0, "last": 60.0, "change": -20.0, "count": 3}
    assert routes.quiz_trend(newest_first[:1])["change"] is None


def test_submit_scores_each_question_and_saves_difficulty(client):
    doc_id, ids = make_doc_with_questions(client.application)
    answers = {str(ids[0]): 0, str(ids[1]): 1, str(ids[2]): 0, str(ids[3]): 0}   # first two right
    data = client.post(f"/quiz/submit/{doc_id}", json={"answers": answers}).get_json()

    assert (data["correct"], data["total"], data["score"]) == (2, 4, 50.0)
    assert data["message"] == routes.score_message(50.0)
    assert [r["is_correct"] for r in data["results"]] == [True, True, False, False]
    third = data["results"][2]
    assert (third["chosen_index"], third["correct_index"], third["page"]) == (0, 2, 3)
    assert third["explanation"] == "because 2"
    with client.application.app_context():
        assert db.session.execute(sa.select(QuizSession.difficulty)).scalar_one() == "hard"


def test_submit_ignores_questions_from_another_document(client):
    doc_a, _ = make_doc_with_questions(client.application, title="A")
    _, ids_b = make_doc_with_questions(client.application, title="B")
    r = client.post(f"/quiz/submit/{doc_a}", json={"answers": {str(ids_b[0]): 0}})
    assert r.status_code == 400 and "error" in r.get_json()


def test_submit_rejects_empty_or_malformed_answers(client):
    doc_id, _ = make_doc_with_questions(client.application)
    assert client.post(f"/quiz/submit/{doc_id}", json={}).status_code == 400
    assert client.post(f"/quiz/submit/{doc_id}", data="not json").status_code == 400
    assert client.post(f"/quiz/submit/{doc_id}", json={"answers": {"abc": 1}}).status_code == 400
    assert client.post("/quiz/submit/999", json={"answers": {"1": 0}}).status_code == 404


def test_quiz_page_has_progress_and_buttons_but_not_the_answers(client, monkeypatch):
    doc_id, _ = make_doc_with_questions(client.application, n=0)
    question = {"question": "Which flag opens a TCP connection?", "options": ["SYN", "FIN", "RST", "URG"],
                "correct_index": 0, "explanation": "SECRET-EXPLANATION", "source": 1}
    monkeypatch.setattr(routes, "doc_chunks", lambda _id: [{"id": 1, "doc_id": doc_id, "page": 2, "text": "SYN opens"}])
    monkeypatch.setattr(llm, "_client", fake_llm({"questions": [question]}))

    page = client.post(f"/quiz/{doc_id}", data={"difficulty": "nonsense", "num_questions": "3"}).get_data(as_text=True)
    assert "Question 1 of 1" in page and "Retry same quiz" in page and "New quiz" in page
    assert "Back to document" in page and 'value="medium"' in page          # bad difficulty falls back
    assert "SECRET-EXPLANATION" not in page and "const CORRECT" not in page   # answers arrive only after submit


def test_dashboard_history_shows_difficulty_score_and_trend(client):
    doc_id, ids = make_doc_with_questions(client.application, difficulty="easy")
    client.post(f"/quiz/submit/{doc_id}", json={"answers": {str(i): 0 for i in ids}})              # 1 / 4
    client.post(f"/quiz/submit/{doc_id}", json={"answers": {str(i): n for n, i in enumerate(ids)}})  # 4 / 4
    page = client.get(f"/document/{doc_id}").get_data(as_text=True)
    assert "Easy" in page and "1 / 4" in page and "4 / 4" in page
    assert "Best <strong>100%</strong>" in page and "Last <strong>100%</strong>" in page and "75 pts" in page


def test_old_databases_get_the_new_difficulty_column(tmp_path):
    from flask import Flask
    app = Flask(__name__)
    app.config["SQLALCHEMY_DATABASE_URI"] = f"sqlite:///{tmp_path / 'old.db'}"
    db.init_app(app)
    with app.app_context():
        with db.engine.begin() as conn:
            conn.execute(sa.text("CREATE TABLE quiz_sessions (id INTEGER PRIMARY KEY, document_id INTEGER, "
                                 "score FLOAT, total_questions INTEGER, correct_answers INTEGER, completed_at DATETIME)"))
        add_missing_columns()
        add_missing_columns()   # running twice is harmless
        columns = {c["name"] for c in sa.inspect(db.engine).get_columns("quiz_sessions")}
        assert "difficulty" in columns
