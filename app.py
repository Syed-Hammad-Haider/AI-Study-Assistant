"""Entry point. Run `python app.py`, then open http://127.0.0.1:5000"""
import logging
import os

from dotenv import load_dotenv
from flask import Flask

from models import add_missing_columns, db
from routes import main_bp

load_dotenv()
log = logging.getLogger(__name__)

HOST, PORT = "127.0.0.1", 5000


def create_app():
    app = Flask(__name__)
    app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "dev-secret-123")
    app.config["SQLALCHEMY_DATABASE_URI"] = os.environ.get("DATABASE_URL", "sqlite:///study_assistant.db")
    app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
    app.config["UPLOAD_FOLDER"] = os.path.join(os.path.dirname(__file__), "uploads")
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024

    os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

    db.init_app(app)
    app.register_blueprint(main_bp)

    with app.app_context():
        db.create_all()
        add_missing_columns()
    log.info("Database ready")
    return app


def startup_message():
    key = os.environ.get("GROQ_API_KEY", "")
    lines = []
    if not key or key.startswith("gsk_your"):
        lines += ["WARNING: GROQ_API_KEY is not set, so the AI features will not work.",
                  "  1. Get a free key at https://console.groq.com",
                  "  2. Copy .env.example to .env and paste the key in", ""]
    else:
        lines.append("Groq API key loaded.")
    lines.append(f"AI Study Assistant running at http://{HOST}:{PORT}")
    return "\n".join(lines)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    app = create_app()
    print(startup_message())
    # The local vector database allows only one process to open it, so no auto-reloader.
    app.run(debug=os.environ.get("FLASK_DEBUG", "0") == "1", use_reloader=False, host=HOST, port=PORT)
