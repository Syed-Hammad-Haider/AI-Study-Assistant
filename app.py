"""
app.py  —  Entry point for AI Study Assistant
Run with:  python app.py
Then open: http://127.0.0.1:5000
"""

import os
from flask import Flask
from dotenv import load_dotenv
from models import add_missing_columns, db
from routes import main_bp

load_dotenv()   # reads .env file automatically


def create_app():
    app = Flask(__name__)

    # ── Config ────────────────────────────────────────────────────────────────
    app.config["SECRET_KEY"]               = os.environ.get("SECRET_KEY", "dev-secret-123")
    app.config["SQLALCHEMY_DATABASE_URI"]  = os.environ.get("DATABASE_URL", "sqlite:///study_assistant.db")
    app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
    app.config["UPLOAD_FOLDER"]            = os.path.join(os.path.dirname(__file__), "uploads")
    app.config["MAX_CONTENT_LENGTH"]       = 16 * 1024 * 1024   # 16 MB

    os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

    # ── Extensions ────────────────────────────────────────────────────────────
    db.init_app(app)
    app.register_blueprint(main_bp)

    # ── Create tables ─────────────────────────────────────────────────────────
    with app.app_context():
        db.create_all()
        add_missing_columns()
        print("✅  Database ready.")

    return app


if __name__ == "__main__":
    app = create_app()
    key = os.environ.get("GROQ_API_KEY", "")
    if not key or key.startswith("gsk_your"):
        print("\n⚠️  WARNING: GROQ_API_KEY not set!")
        print("   1. Go to https://console.groq.com and get a FREE key")
        print("   2. Copy .env.example to .env and paste your key\n")
    else:
        print(f"✅  Groq API key loaded ({key[:12]}...)")
    print("🚀  Starting at http://127.0.0.1:5000\n")
    # use_reloader=False: the local vector database allows only one process to open it
    app.run(debug=os.environ.get("FLASK_DEBUG", "0") == "1", use_reloader=False, host="127.0.0.1", port=5000)
