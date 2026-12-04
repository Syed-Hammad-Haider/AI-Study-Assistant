"""Every page and JSON endpoint of the app. The study logic itself lives in study/."""
import logging
import os

from flask import Blueprint, current_app, jsonify, redirect, render_template, request, url_for
from werkzeug.utils import secure_filename

from friendly_errors import friendly_message
from models import Chunk, Document, Flashcard, QuizQuestion, QuizSession, db
from study import features
from study.ingest import chunk_pages, extract_pdf_pages, text_to_pages
from study.retrieval import Retriever
from title_utils import MAX_LEN as TITLE_MAX_LEN, pdf_metadata_title, pick_title

log = logging.getLogger(__name__)
main_bp = Blueprint("main", __name__)

# Shared by all requests; the embedding models load on first use, not at import.
retriever = Retriever()

ALLOWED_EXTENSIONS = {"pdf", "txt"}
DIFFICULTIES = ("easy", "medium", "hard")
MIN_TEXT_CHARS = 50

SCORE_BANDS = [
    (90, "Excellent. You know this material well."),
    (70, "Good work. Review the questions you missed and you're there."),
    (50, "Getting there. Re-read the pages linked below, then retry."),
    (0, "This topic needs more time. Start with the pages linked below."),
]


def allowed(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def show_error(msg, status=400, title="Something went wrong"):
    return render_template("error.html", msg=msg, title=title), status


def ai_failed(exc, as_json=False):
    """Log the real error for the developer; show the student a message they can act on."""
    log.exception("AI request failed")
    msg = friendly_message(exc)
    if as_json:
        return jsonify({"error": msg}), 503
    return show_error(msg, 503, title="The AI couldn't finish that")


def doc_chunks(doc_id):
    rows = Chunk.query.filter_by(document_id=doc_id).order_by(Chunk.page, Chunk.idx).all()
    return [c.as_dict() for c in rows]


def ensure_indexed(doc_id, chunks):
    """Documents uploaded while the vector models were unavailable get embedded on first use."""
    store = retriever.store
    if store is not None and chunks and not store.has_doc(doc_id):
        store.add(chunks)


def score_message(score):
    return next(msg for floor, msg in SCORE_BANDS if score >= floor)


def quiz_trend(sessions):
    """Best and last score for the history table. Expects sessions newest first."""
    if not sessions:
        return None
    last = sessions[0].score
    change = round(last - sessions[1].score, 1) if len(sessions) > 1 else None
    return {"best": max(s.score for s in sessions), "last": last, "change": change, "count": len(sessions)}


@main_bp.route("/")
def index():
    docs = Document.query.order_by(Document.created_at.desc()).all()
    return render_template("index.html", documents=docs)


@main_bp.route("/upload", methods=["POST"])
def upload():
    title = request.form.get("title", "").strip()[:TITLE_MAX_LEN]
    pasted_text = request.form.get("pasted_text", "").strip()
    file = request.files.get("file")
    meta_title = None

    if pasted_text:
        raw_text = pasted_text
        filename = "pasted_text.txt"
        pages = text_to_pages(raw_text)
    elif file and file.filename:
        if not allowed(file.filename):
            return show_error("Only PDF and TXT files are supported.", title="Unsupported file")
        filename = secure_filename(file.filename) or "upload"
        save_path = os.path.join(current_app.config["UPLOAD_FOLDER"], filename)
        file.save(save_path)

        if filename.lower().endswith(".pdf"):
            pages = extract_pdf_pages(save_path)
            meta_title = pdf_metadata_title(save_path)
            raw_text = "\n\n".join(text for _, text in pages)
            if not raw_text:
                return show_error("This PDF has no readable text (it may be a scanned image). "
                                  "Try pasting the text instead.", title="No text found")
        else:
            with open(save_path, "r", encoding="utf-8", errors="ignore") as f:
                raw_text = f.read()
            pages = text_to_pages(raw_text)
    else:
        return show_error("Please choose a file or paste some text.", title="Nothing to upload")

    if len(raw_text.strip()) < MIN_TEXT_CHARS:
        return show_error("That text is too short to study from. Please add more content.",
                          title="Not enough text")

    if not title:
        first_page = pages[0][1] if pages else raw_text
        title = pick_title(filename, first_page, raw_text, meta_title=meta_title)

    doc = Document(title=title, filename=filename, raw_text=raw_text, num_pages=len(pages))
    db.session.add(doc)
    db.session.flush()   # assigns doc.id so the chunks can point at it
    for c in chunk_pages(pages):
        db.session.add(Chunk(document_id=doc.id, page=c["page"], idx=c["idx"], text=c["text"]))
    db.session.commit()
    try:
        retriever.index(doc_chunks(doc.id))
    except Exception as exc:
        log.warning("Vector indexing failed, keyword search still works: %s", exc)
    return redirect(url_for("main.dashboard", doc_id=doc.id))


@main_bp.route("/document/<int:doc_id>")
def dashboard(doc_id):
    doc = db.get_or_404(Document, doc_id)
    sessions = (QuizSession.query.filter_by(document_id=doc_id)
                .order_by(QuizSession.completed_at.desc()).all())
    card_count = Flashcard.query.filter_by(document_id=doc_id).count()
    return render_template("dashboard.html", doc=doc, sessions=sessions, fc_count=card_count,
                           trend=quiz_trend(sessions))


@main_bp.route("/document/<int:doc_id>/rename", methods=["POST"])
def rename_doc(doc_id):
    doc = db.get_or_404(Document, doc_id)
    title = " ".join(request.form.get("title", "").split())[:TITLE_MAX_LEN]
    if title:
        doc.title = title
        db.session.commit()
    return redirect(url_for("main.dashboard", doc_id=doc.id))


@main_bp.route("/document/<int:doc_id>/delete", methods=["POST"])
def delete_doc(doc_id):
    doc = db.get_or_404(Document, doc_id)
    db.session.delete(doc)
    db.session.commit()
    try:
        retriever.forget(doc_id)
    except Exception as exc:
        log.warning("Could not remove vectors for document %s: %s", doc_id, exc)
    return redirect(url_for("main.index"))


@main_bp.route("/summary/<int:doc_id>", methods=["POST"])
def summary(doc_id):
    doc = db.get_or_404(Document, doc_id)
    topic = request.form.get("topic", "").strip() or None
    try:
        data = features.generate_summary(doc_id, doc_chunks(doc_id), retriever, topic=topic)
    except Exception as exc:
        return ai_failed(exc)
    return render_template("summary.html", doc=doc, summary=data)


@main_bp.route("/flashcards/<int:doc_id>", methods=["POST"])
def flashcards(doc_id):
    """Cards are generated once per document and reused, so revisiting costs no API call."""
    doc = db.get_or_404(Document, doc_id)
    existing = Flashcard.query.filter_by(document_id=doc_id).all()
    if existing:
        return render_template("flashcards.html", doc=doc, flashcards=existing, fresh=False)

    try:
        cards = features.generate_flashcards(doc_id, doc_chunks(doc_id), retriever)
    except Exception as exc:
        return ai_failed(exc)

    saved = [Flashcard(document_id=doc_id, term=c["term"], definition=c["definition"], page=c.get("page"))
             for c in cards]
    db.session.add_all(saved)
    db.session.commit()
    return render_template("flashcards.html", doc=doc, flashcards=saved, fresh=True)


@main_bp.route("/quiz/<int:doc_id>", methods=["POST"])
def quiz(doc_id):
    doc = db.get_or_404(Document, doc_id)
    difficulty = request.form.get("difficulty", "medium")
    if difficulty not in DIFFICULTIES:
        difficulty = "medium"
    try:
        num_questions = int(request.form.get("num_questions", 5))
    except ValueError:
        num_questions = 5
    num_questions = max(3, min(num_questions, 10))
    topic = request.form.get("topic", "").strip() or None

    try:
        generated = features.generate_quiz(doc_id, doc_chunks(doc_id), retriever, difficulty=difficulty,
                                           num_questions=num_questions, topic=topic)
    except Exception as exc:
        return ai_failed(exc)
    if not generated:
        return show_error("The AI couldn't write questions from these notes. Please try again.", 503,
                          title="The AI couldn't finish that")

    questions = []
    for q in generated:
        question = QuizQuestion(document_id=doc_id, question_text=q["question"],
                                correct_index=int(q["correct_index"]), explanation=q.get("explanation", ""),
                                difficulty=difficulty, page=q.get("page"))
        question.set_options(q["options"])
        questions.append(question)
    db.session.add_all(questions)
    db.session.commit()

    return render_template("quiz.html", doc=doc, questions=questions, difficulty=difficulty,
                           num_questions=num_questions)


@main_bp.route("/quiz/submit/<int:doc_id>", methods=["POST"])
def submit_quiz(doc_id):
    db.get_or_404(Document, doc_id)
    answers = (request.get_json(silent=True) or {}).get("answers") or {}   # {"question_id": chosen_index}
    try:
        question_ids = [int(k) for k in answers]
    except (TypeError, ValueError):
        return jsonify({"error": "Those answers didn't look right. Please reload the quiz."}), 400

    questions = (QuizQuestion.query
                 .filter(QuizQuestion.document_id == doc_id, QuizQuestion.id.in_(question_ids))
                 .order_by(QuizQuestion.id).all())
    if not questions:
        return jsonify({"error": "No answers were received for this quiz."}), 400

    results = []
    for q in questions:
        try:
            chosen = int(answers.get(str(q.id), -1))
        except (TypeError, ValueError):
            chosen = -1
        results.append({
            "id": q.id,
            "question": q.question_text,
            "options": q.get_options(),
            "chosen_index": chosen,
            "correct_index": q.correct_index,
            "is_correct": chosen == q.correct_index,
            "explanation": q.explanation,
            "page": q.page,
        })

    total = len(results)
    correct = sum(r["is_correct"] for r in results)
    score = round(correct / total * 100, 1)
    db.session.add(QuizSession(document_id=doc_id, score=score, total_questions=total,
                               correct_answers=correct, difficulty=questions[0].difficulty))
    db.session.commit()

    return jsonify({"score": score, "correct": correct, "total": total,
                    "message": score_message(score), "results": results})


@main_bp.route("/ask/<int:doc_id>", methods=["POST"])
def ask(doc_id):
    db.get_or_404(Document, doc_id)
    question = str((request.get_json(silent=True) or {}).get("question", "")).strip()
    if not question:
        return jsonify({"error": "Please enter a question."}), 400

    try:
        chunks = doc_chunks(doc_id)
        ensure_indexed(doc_id, chunks)
        result = features.answer_question(question, doc_id, chunks, retriever)
    except Exception as exc:
        return ai_failed(exc, as_json=True)

    return jsonify({"answer": result["answer"], "sources": result["sources"], "pages": result["pages"],
                    "search_mode": result["retrieval"]["mode_used"],
                    "retrieval_ms": round(result["retrieval"]["ms"], 1),
                    "llm_ms": round(result["usage"]["llm_ms"], 1)})


@main_bp.app_errorhandler(404)
def not_found(_exc):
    if request.is_json:
        return jsonify({"error": "That document no longer exists."}), 404
    return show_error("We couldn't find that page. The document may have been deleted.", 404,
                      title="Page not found")


@main_bp.app_errorhandler(413)
def too_large(_exc):
    return show_error("That file is larger than 16 MB. Try a smaller file or paste the text.", 413,
                      title="File too large")


@main_bp.app_errorhandler(500)
def server_error(_exc):
    msg = "Something went wrong on our side. Please try again."
    if request.is_json:
        return jsonify({"error": msg}), 500
    return show_error(msg, 500)
