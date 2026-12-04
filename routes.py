"""
routes.py  —  All URL routes for the AI Study Assistant
"""

import logging
import os
from flask import Blueprint, request, jsonify, render_template, redirect, url_for, current_app

from werkzeug.utils import secure_filename

from models import db, Document, Chunk, Flashcard, QuizQuestion, QuizSession
from friendly_errors import friendly_message
from study import features
from study.ingest import chunk_pages, extract_pdf_pages, text_to_pages
from study.retrieval import Retriever
from title_utils import MAX_LEN as TITLE_MAX_LEN, pdf_metadata_title, pick_title

retriever = Retriever()   # one shared search engine; models load on first use

main_bp = Blueprint("main", __name__)
log = logging.getLogger(__name__)

ALLOWED = {"pdf", "txt"}
DIFFICULTIES = ("easy", "medium", "hard")


def allowed(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED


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
    return [c.as_dict() for c in Chunk.query.filter_by(document_id=doc_id).order_by(Chunk.page, Chunk.idx).all()]


def ensure_indexed(doc_id, chunks):
    """Documents uploaded before vectors were available get indexed on first use."""
    store = retriever.store
    if store is not None and chunks and not store.has_doc(doc_id):
        store.add(chunks)


# ── HOME ──────────────────────────────────────────────────────────────────────
@main_bp.route("/")
def index():
    docs = Document.query.order_by(Document.created_at.desc()).all()
    return render_template("index.html", documents=docs)


# ── UPLOAD ────────────────────────────────────────────────────────────────────
@main_bp.route("/upload", methods=["POST"])
def upload():
    title       = request.form.get("title", "").strip()[:TITLE_MAX_LEN]
    pasted_text = request.form.get("pasted_text", "").strip()
    file        = request.files.get("file")

    raw_text   = ""
    filename   = "pasted.txt"
    pages      = []
    meta_title = None

    if pasted_text:
        raw_text = pasted_text
        filename = "pasted_text.txt"
        pages    = text_to_pages(raw_text)

    elif file and file.filename:
        if not allowed(file.filename):
            return show_error("Only PDF and TXT files are supported.", title="Unsupported file")
        filename = secure_filename(file.filename) or "upload"
        save_path = os.path.join(current_app.config["UPLOAD_FOLDER"], filename)
        file.save(save_path)

        if filename.lower().endswith(".pdf"):
            pages      = extract_pdf_pages(save_path)
            meta_title = pdf_metadata_title(save_path)
            raw_text = "\n\n".join(t for _, t in pages)
            if not raw_text:
                return show_error("This PDF has no readable text (it may be a scanned image). "
                                  "Try pasting the text instead.", title="No text found")
        else:
            with open(save_path, "r", encoding="utf-8", errors="ignore") as f:
                raw_text = f.read()
            pages = text_to_pages(raw_text)
    else:
        return show_error("Please choose a file or paste some text.", title="Nothing to upload")

    if len(raw_text.strip()) < 50:
        return show_error("That text is too short to study from. Please add more content.",
                          title="Not enough text")

    if not title:
        first_page = pages[0][1] if pages else raw_text
        title = pick_title(filename, first_page, raw_text, meta_title=meta_title)

    doc = Document(title=title, filename=filename, raw_text=raw_text, num_pages=len(pages))
    db.session.add(doc)
    db.session.flush()                       # gives doc.id before commit
    for c in chunk_pages(pages):
        db.session.add(Chunk(document_id=doc.id, page=c["page"], idx=c["idx"], text=c["text"]))
    db.session.commit()
    try:
        retriever.index(doc_chunks(doc.id))  # embed chunks into the vector store
    except Exception as e:
        current_app.logger.warning("Vector indexing failed, keyword search still works: %s", e)
    return redirect(url_for("main.dashboard", doc_id=doc.id))


# ── DASHBOARD ─────────────────────────────────────────────────────────────────
@main_bp.route("/document/<int:doc_id>")
def dashboard(doc_id):
    doc      = Document.query.get_or_404(doc_id)
    sessions = QuizSession.query.filter_by(document_id=doc_id)\
                                .order_by(QuizSession.completed_at.desc()).all()
    fc_count = Flashcard.query.filter_by(document_id=doc_id).count()
    return render_template("dashboard.html", doc=doc, sessions=sessions, fc_count=fc_count,
                           trend=quiz_trend(sessions))


@main_bp.route("/document/<int:doc_id>/rename", methods=["POST"])
def rename_doc(doc_id):
    doc   = Document.query.get_or_404(doc_id)
    title = " ".join(request.form.get("title", "").split())[:TITLE_MAX_LEN]
    if title:
        doc.title = title
        db.session.commit()
    return redirect(url_for("main.dashboard", doc_id=doc.id))


# ── SUMMARY ───────────────────────────────────────────────────────────────────
@main_bp.route("/summary/<int:doc_id>", methods=["POST"])
def summary(doc_id):
    doc = Document.query.get_or_404(doc_id)
    try:
        topic = request.form.get("topic", "").strip() or None
        data  = features.generate_summary(doc_id, doc_chunks(doc_id), retriever, topic=topic)
    except Exception as e:
        return ai_failed(e)
    return render_template("summary.html", doc=doc, summary=data)


# ── FLASHCARDS ────────────────────────────────────────────────────────────────
@main_bp.route("/flashcards/<int:doc_id>", methods=["POST"])
def flashcards(doc_id):
    doc = Document.query.get_or_404(doc_id)

    # Use cached if already generated
    existing = Flashcard.query.filter_by(document_id=doc_id).all()
    if existing:
        return render_template("flashcards.html", doc=doc, flashcards=existing, fresh=False)

    try:
        cards = features.generate_flashcards(doc_id, doc_chunks(doc_id), retriever)
    except Exception as e:
        return ai_failed(e)

    for c in cards:
        db.session.add(Flashcard(document_id=doc_id,
                                 term=c["term"],
                                 definition=c["definition"],
                                 page=c.get("page")))
    db.session.commit()

    all_cards = Flashcard.query.filter_by(document_id=doc_id).all()
    return render_template("flashcards.html", doc=doc, flashcards=all_cards, fresh=True)


# ── QUIZ ──────────────────────────────────────────────────────────────────────
@main_bp.route("/quiz/<int:doc_id>", methods=["POST"])
def quiz(doc_id):
    doc        = Document.query.get_or_404(doc_id)
    difficulty = request.form.get("difficulty", "medium")
    if difficulty not in DIFFICULTIES:
        difficulty = "medium"
    try:
        num_q  = int(request.form.get("num_questions", 5))
    except ValueError:
        num_q  = 5
    num_q      = max(3, min(num_q, 10))

    try:
        topic  = request.form.get("topic", "").strip() or None
        raw_qs = features.generate_quiz(doc_id, doc_chunks(doc_id), retriever, difficulty=difficulty,
                                        num_questions=num_q, topic=topic)
    except Exception as e:
        return ai_failed(e)

    if not raw_qs:
        return show_error("The AI couldn't write questions from these notes. Please try again.", 503,
                          title="The AI couldn't finish that")

    questions = []
    for q in raw_qs:
        obj = QuizQuestion(
            document_id=doc_id,
            question_text=q["question"],
            correct_index=int(q["correct_index"]),
            explanation=q.get("explanation", ""),
            difficulty=difficulty,
            page=q.get("page"),
        )
        obj.set_options(q["options"])
        db.session.add(obj)
        questions.append(obj)
    db.session.commit()

    return render_template("quiz.html", doc=doc, questions=questions, difficulty=difficulty,
                           num_questions=num_q)


# ── SUBMIT QUIZ ───────────────────────────────────────────────────────────────
SCORE_BANDS = [
    (90, "Excellent. You know this material well."),
    (70, "Good work. Review the questions you missed and you're there."),
    (50, "Getting there. Re-read the pages linked below, then retry."),
    (0,  "This topic needs more time. Start with the pages linked below."),
]


def score_message(score):
    return next(msg for floor, msg in SCORE_BANDS if score >= floor)


def quiz_trend(sessions):
    """Best and last score for the history table; sessions arrive newest first."""
    if not sessions:
        return None
    last = sessions[0].score
    change = round(last - sessions[1].score, 1) if len(sessions) > 1 else None
    return {"best": max(s.score for s in sessions), "last": last, "change": change, "count": len(sessions)}


@main_bp.route("/quiz/submit/<int:doc_id>", methods=["POST"])
def submit_quiz(doc_id):
    Document.query.get_or_404(doc_id)
    answers = (request.get_json(silent=True) or {}).get("answers") or {}   # {"question_id": chosen_index}

    try:
        qids = [int(k) for k in answers]
    except (TypeError, ValueError):
        return jsonify({"error": "Those answers didn't look right. Please reload the quiz."}), 400
    questions = (QuizQuestion.query
                 .filter(QuizQuestion.document_id == doc_id, QuizQuestion.id.in_(qids))
                 .order_by(QuizQuestion.id).all())
    if not questions:
        return jsonify({"error": "No answers were received for this quiz."}), 400

    correct = 0
    results = []
    for q in questions:
        try:
            chosen = int(answers.get(str(q.id), -1))
        except (TypeError, ValueError):
            chosen = -1
        is_correct = chosen == q.correct_index
        correct += is_correct
        results.append({
            "id":            q.id,
            "question":      q.question_text,
            "options":       q.get_options(),
            "chosen_index":  chosen,
            "correct_index": q.correct_index,
            "is_correct":    is_correct,
            "explanation":   q.explanation,
            "page":          q.page,
        })

    total = len(questions)
    score = round(correct / total * 100, 1)
    db.session.add(QuizSession(document_id=doc_id, score=score, total_questions=total,
                               correct_answers=correct, difficulty=questions[0].difficulty))
    db.session.commit()

    return jsonify({"score": score, "correct": correct, "total": total,
                    "message": score_message(score), "results": results})


# ── ASK A QUESTION ────────────────────────────────────────────────────────────
@main_bp.route("/ask/<int:doc_id>", methods=["POST"])
def ask(doc_id):
    doc      = Document.query.get_or_404(doc_id)
    question = str((request.get_json(silent=True) or {}).get("question", "")).strip()
    if not question:
        return jsonify({"error": "Please enter a question."}), 400

    try:
        chunks = doc_chunks(doc_id)
        ensure_indexed(doc_id, chunks)
        r = features.answer_question(question, doc_id, chunks, retriever)
    except Exception as e:
        return ai_failed(e, as_json=True)

    return jsonify({"answer": r["answer"], "sources": r["sources"], "pages": r["pages"],
                    "search_mode": r["retrieval"]["mode_used"],
                    "retrieval_ms": round(r["retrieval"]["ms"], 1),
                    "llm_ms": round(r["usage"]["llm_ms"], 1)})


# ── DELETE ────────────────────────────────────────────────────────────────────
@main_bp.route("/document/<int:doc_id>/delete", methods=["POST"])
def delete_doc(doc_id):
    doc = Document.query.get_or_404(doc_id)
    db.session.delete(doc)
    db.session.commit()
    try:
        retriever.forget(doc_id)
    except Exception as e:
        current_app.logger.warning("Could not remove vectors: %s", e)
    return redirect(url_for("main.index"))


@main_bp.app_errorhandler(404)
def not_found(_exc):
    if request.is_json:
        return jsonify({"error": "That document no longer exists."}), 404
    return show_error("We couldn't find that page. The document may have been deleted.", 404, title="Page not found")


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
