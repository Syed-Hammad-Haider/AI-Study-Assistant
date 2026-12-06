"""All settings in one place. Override any of them in your .env file."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
QDRANT_DIR = DATA_DIR / "qdrant"          # local vector database (files on disk, no server)
RESULTS_FILE = ROOT / "results.csv"       # every evaluation run appends a row here

# LLM (Groq speaks the OpenAI API format)
LLM_MODEL = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "llama-3.3-70b-versatile")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
# USD per 1M tokens (input, output). Check console.groq.com pricing and update if changed.
PRICES = {"llama-3.3-70b-versatile": (0.59, 0.79), "llama-3.1-8b-instant": (0.05, 0.08)}

# Chunking
CHUNK_CHARS = int(os.getenv("CHUNK_CHARS", 900))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 150))

# Local models (free, download once, ~100 MB)
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
USE_VECTORS = os.getenv("USE_VECTORS", "1") == "1"   # set 0 to run keyword-only (no torch needed)

# Retrieval
CANDIDATES = 20
TOP_K = 5
RRF_K = 60
DEFAULT_MODE = os.getenv("RETRIEVAL_MODE", "hybrid")   # hybrid_rerank costs ~780 ms more per search for no clear gain (see README "Findings")

# Budget for summary / flashcards / quiz context
COVERAGE_CHARS = 12000
