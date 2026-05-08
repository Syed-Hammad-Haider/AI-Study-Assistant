"""
routes.py  —  All URL routes for the AI Study Assistant
"""

import os
import json
from flask import Blueprint, request, jsonify, render_template, redirect, url_for, current_app

try:
    import pdfplumber
    HAS_PDF = True
except ImportError:
    HAS_PDF = False

from models import db, Document, Flashcard, QuizQuestion, QuizSession
from ai_engine import generate_summary, generate_flashcards, generate_quiz, answer_question

main_bp = Blueprint("main", __name__)

ALLOWED = {"pdf", "txt"}


def allowed(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED


def extract_pdf_text(filepath):
    text = ""
    if HAS_PDF:
        with pdfplumber.open(filepath) as pdf:
            for page in pdf.pages:
                t = page.extract_text()
                if t:
                    text += t + "\n"
    return text.strip()


# ── HOME ──────────────────────────────────────────────────────────────────────
@main_bp.route("/")
def index():
    docs = Document.query.order_by(Document.created_at.desc()).all()
    return render_template("index.html", documents=docs)


# ── UPLOAD ────────────────────────────────────────────────────────────────────
@main_bp.route("/upload", methods=["POST"])
def upload():
    title       = request.form.get("title", "").strip() or "Untitled"
    pasted_text = request.form.get("pasted_text", "").strip()
    file        = request.files.get("file")

    raw_text = ""
    filename = "pasted.txt"

    if pasted_text:
        raw_text = pasted_text
        filename = "pasted_text.txt"

    elif file and file.filename:
        if not allowed(file.filename):
            return render_template("error.html",
                                   msg="Only PDF and TXT files are supported."), 400
        filename = file.filename
        save_path = os.path.join(current_app.config["UPLOAD_FOLDER"], filename)
        file.save(save_path)

        if filename.lower().endswith(".pdf"):
            raw_text = extract_pdf_text(save_path)
            if not raw_text:
                return render_template("error.html",
                                       msg="Could not extract text from this PDF. "
                                           "Try copy-pasting the text instead."), 400
        else:
            with open(save_path, "r", encoding="utf-8", errors="ignore") as f:
                raw_text = f.read()
    else:
        return render_template("error.html", msg="Please upload a file or paste text."), 400

    if len(raw_text.strip()) < 50:
        return render_template("error.html",
                               msg="Text is too short. Please provide more content."), 400

    doc = Document(title=title, filename=filename, raw_text=raw_text)
    db.session.add(doc)
    db.session.commit()
    return redirect(url_for("main.dashboard", doc_id=doc.id))


# ── DASHBOARD ─────────────────────────────────────────────────────────────────
@main_bp.route("/document/<int:doc_id>")
def dashboard(doc_id):
    doc      = Document.query.get_or_404(doc_id)
    sessions = QuizSession.query.filter_by(document_id=doc_id)\
                                .order_by(QuizSession.completed_at.desc()).all()
    fc_count = Flashcard.query.filter_by(document_id=doc_id).count()
    return render_template("dashboard.html", doc=doc, sessions=sessions, fc_count=fc_count)


# ── SUMMARY ───────────────────────────────────────────────────────────────────
@main_bp.route("/summary/<int:doc_id>", methods=["POST"])
def summary(doc_id):
    doc = Document.query.get_or_404(doc_id)
    try:
        data = generate_summary(doc.raw_text)
    except Exception as e:
        return render_template("error.html", msg=f"AI Error: {str(e)}"), 500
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
        cards = generate_flashcards(doc.raw_text)
    except Exception as e:
        return render_template("error.html", msg=f"AI Error: {str(e)}"), 500

    for c in cards:
        db.session.add(Flashcard(document_id=doc_id,
                                 term=c["term"],
                                 definition=c["definition"]))
    db.session.commit()

    all_cards = Flashcard.query.filter_by(document_id=doc_id).all()
    return render_template("flashcards.html", doc=doc, flashcards=all_cards, fresh=True)


# ── QUIZ ──────────────────────────────────────────────────────────────────────
@main_bp.route("/quiz/<int:doc_id>", methods=["POST"])
def quiz(doc_id):
    doc        = Document.query.get_or_404(doc_id)
    difficulty = request.form.get("difficulty", "medium")
    num_q      = int(request.form.get("num_questions", 5))
    num_q      = max(3, min(num_q, 10))

    try:
        raw_qs = generate_quiz(doc.raw_text, difficulty=difficulty, num_questions=num_q)
    except Exception as e:
        return render_template("error.html", msg=f"AI Error: {str(e)}"), 500

    if not raw_qs:
        return render_template("error.html",
                               msg="Could not generate quiz questions. Please try again."), 500

    questions = []
    for q in raw_qs:
        obj = QuizQuestion(
            document_id=doc_id,
            question_text=q["question"],
            correct_index=int(q["correct_index"]),
            explanation=q.get("explanation", ""),
            difficulty=difficulty,
        )
        obj.set_options(q["options"])
        db.session.add(obj)
        questions.append(obj)
    db.session.commit()

    return render_template("quiz.html", doc=doc, questions=questions, difficulty=difficulty)


# ── SUBMIT QUIZ ───────────────────────────────────────────────────────────────
@main_bp.route("/quiz/submit/<int:doc_id>", methods=["POST"])
def submit_quiz(doc_id):
    Document.query.get_or_404(doc_id)
    data    = request.get_json()
    answers = data.get("answers", {})   # { "question_id": chosen_index }

    qids      = [int(k) for k in answers.keys()]
    questions = QuizQuestion.query.filter(QuizQuestion.id.in_(qids)).all()

    correct  = 0
    results  = []

    for q in questions:
        chosen     = int(answers.get(str(q.id), -1))
        is_correct = (chosen == q.correct_index)
        if is_correct:
            correct += 1
        results.append({
            "question":      q.question_text,
            "options":       q.get_options(),
            "chosen_index":  chosen,
            "correct_index": q.correct_index,
            "is_correct":    is_correct,
            "explanation":   q.explanation,
        })

    total = len(questions)
    score = round((correct / total) * 100, 1) if total > 0 else 0

    session = QuizSession(
        document_id=doc_id,
        score=score,
        total_questions=total,
        correct_answers=correct,
    )
    db.session.add(session)
    db.session.commit()

    return jsonify({"score": score, "correct": correct, "total": total, "results": results})


# ── ASK A QUESTION ────────────────────────────────────────────────────────────
@main_bp.route("/ask/<int:doc_id>", methods=["POST"])
def ask(doc_id):
    doc      = Document.query.get_or_404(doc_id)
    question = (request.get_json() or {}).get("question", "").strip()
    if not question:
        return jsonify({"error": "Please enter a question."}), 400

    try:
        result = answer_question(question, doc.raw_text)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    return jsonify(result)


# ── DELETE ────────────────────────────────────────────────────────────────────
@main_bp.route("/document/<int:doc_id>/delete", methods=["POST"])
def delete_doc(doc_id):
    doc = Document.query.get_or_404(doc_id)
    db.session.delete(doc)
    db.session.commit()
    return redirect(url_for("main.index"))
