"""
models.py  —  All database tables
"""
from flask_sqlalchemy import SQLAlchemy
from datetime import datetime
import json

db = SQLAlchemy()


class Document(db.Model):
    __tablename__ = 'documents'
    id         = db.Column(db.Integer, primary_key=True)
    title      = db.Column(db.String(255), nullable=False, default='Untitled')
    filename   = db.Column(db.String(255), nullable=False)
    raw_text   = db.Column(db.Text, nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    flashcards = db.relationship('Flashcard',    backref='document', lazy=True, cascade='all, delete-orphan')
    questions  = db.relationship('QuizQuestion', backref='document', lazy=True, cascade='all, delete-orphan')
    sessions   = db.relationship('QuizSession',  backref='document', lazy=True, cascade='all, delete-orphan')


class Flashcard(db.Model):
    __tablename__ = 'flashcards'
    id          = db.Column(db.Integer, primary_key=True)
    document_id = db.Column(db.Integer, db.ForeignKey('documents.id'), nullable=False)
    term        = db.Column(db.Text, nullable=False)
    definition  = db.Column(db.Text, nullable=False)
    created_at  = db.Column(db.DateTime, default=datetime.utcnow)


class QuizQuestion(db.Model):
    __tablename__ = 'quiz_questions'
    id            = db.Column(db.Integer, primary_key=True)
    document_id   = db.Column(db.Integer, db.ForeignKey('documents.id'), nullable=False)
    question_text = db.Column(db.Text, nullable=False)
    options       = db.Column(db.Text, nullable=False)   # JSON list
    correct_index = db.Column(db.Integer, nullable=False)
    explanation   = db.Column(db.Text, nullable=True)
    difficulty    = db.Column(db.String(20), default='medium')
    created_at    = db.Column(db.DateTime, default=datetime.utcnow)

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
    completed_at    = db.Column(db.DateTime, default=datetime.utcnow)
