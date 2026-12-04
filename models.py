"""Database tables: documents, their page-numbered chunks, and the study material made from them."""
import json
from datetime import datetime, timezone

from flask_sqlalchemy import SQLAlchemy
from sqlalchemy import inspect, text

db = SQLAlchemy()


def utc_now():
    return datetime.now(timezone.utc)


class Document(db.Model):
    __tablename__ = 'documents'
    id         = db.Column(db.Integer, primary_key=True)
    title      = db.Column(db.String(255), nullable=False, default='Untitled')
    filename   = db.Column(db.String(255), nullable=False)
    raw_text   = db.Column(db.Text, nullable=False)
    created_at = db.Column(db.DateTime, default=utc_now)

    num_pages  = db.Column(db.Integer, default=0)

    chunks     = db.relationship('Chunk',        backref='document', lazy=True, cascade='all, delete-orphan')
    flashcards = db.relationship('Flashcard',    backref='document', lazy=True, cascade='all, delete-orphan')
    questions  = db.relationship('QuizQuestion', backref='document', lazy=True, cascade='all, delete-orphan')
    sessions   = db.relationship('QuizSession',  backref='document', lazy=True, cascade='all, delete-orphan')


class Chunk(db.Model):
    """About 900 characters that never cross a page break, so a citation always names one page."""
    __tablename__ = 'chunks'
    id          = db.Column(db.Integer, primary_key=True)
    document_id = db.Column(db.Integer, db.ForeignKey('documents.id'), nullable=False, index=True)
    page        = db.Column(db.Integer, nullable=False)
    idx         = db.Column(db.Integer, nullable=False)
    text        = db.Column(db.Text, nullable=False)

    def as_dict(self):
        return {"id": self.id, "doc_id": self.document_id, "page": self.page, "text": self.text}


class Flashcard(db.Model):
    __tablename__ = 'flashcards'
    id          = db.Column(db.Integer, primary_key=True)
    document_id = db.Column(db.Integer, db.ForeignKey('documents.id'), nullable=False)
    term        = db.Column(db.Text, nullable=False)
    definition  = db.Column(db.Text, nullable=False)
    page        = db.Column(db.Integer, nullable=True)
    created_at  = db.Column(db.DateTime, default=utc_now)


class QuizQuestion(db.Model):
    __tablename__ = 'quiz_questions'
    id            = db.Column(db.Integer, primary_key=True)
    document_id   = db.Column(db.Integer, db.ForeignKey('documents.id'), nullable=False)
    question_text = db.Column(db.Text, nullable=False)
    options       = db.Column(db.Text, nullable=False)   # JSON list of 4 strings
    correct_index = db.Column(db.Integer, nullable=False)
    explanation   = db.Column(db.Text, nullable=True)
    difficulty    = db.Column(db.String(20), default='medium')
    page          = db.Column(db.Integer, nullable=True)
    created_at    = db.Column(db.DateTime, default=utc_now)

    def get_options(self):
        return json.loads(self.options)

    def set_options(self, lst):
        self.options = json.dumps(lst)


class QuizSession(db.Model):
    __tablename__ = 'quiz_sessions'
    id              = db.Column(db.Integer, primary_key=True)
    document_id     = db.Column(db.Integer, db.ForeignKey('documents.id'), nullable=False)
    score           = db.Column(db.Float,   nullable=False)
    total_questions = db.Column(db.Integer, nullable=False)
    correct_answers = db.Column(db.Integer, nullable=False)
    difficulty      = db.Column(db.String(20), nullable=True)
    completed_at    = db.Column(db.DateTime, default=utc_now)


# create_all() never alters a table that already exists, so columns added after the
# first release are added here. Each must be nullable so old rows stay valid.
ADDED_COLUMNS = [("quiz_sessions", "difficulty", "VARCHAR(20)")]


def add_missing_columns():
    inspector = inspect(db.engine)
    tables = set(inspector.get_table_names())
    for table, column, sql_type in ADDED_COLUMNS:
        if table in tables and column not in {c["name"] for c in inspector.get_columns(table)}:
            with db.engine.begin() as conn:
                conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {column} {sql_type}"))
