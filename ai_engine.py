"""
ai_engine.py  —  All AI logic using Groq (free Llama 3 API)

Groq runs Llama 3.1 70B for FREE with generous rate limits.
Get your key at: https://console.groq.com
"""
import os
import json
import re
from dotenv import load_dotenv
from groq import Groq

# 1. Load the variables from the .env file
load_dotenv()

# 2. Pull the key using os.environ.get
client = Groq(api_key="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")
# ── Groq client ───────────────────────────────────────────────────────────────

# Model — Llama 3.3 70B (free, fast, very capable)
MODEL = "llama-3.3-70b-versatile"

# Chunk size for splitting large documents
CHUNK_SIZE = 3000   # characters per chunk


# ─────────────────────────────────────────────────────────────────────────────
# HELPER: call Groq and always return clean text
# ─────────────────────────────────────────────────────────────────────────────
def _call(system_prompt: str, user_prompt: str, temperature: float = 0.3) -> str:
    """Make a Groq API call and return the response text."""
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_prompt},
        ],
        temperature=temperature,
        max_tokens=2048,
    )
    return response.choices[0].message.content.strip()


def _parse_json(text: str) -> dict | list:
    """
    Robustly extract JSON from LLM output.
    The model sometimes wraps JSON in ```json ... ``` — this handles that.
    """
    # Strip markdown code fences if present
    text = re.sub(r"```(?:json)?", "", text).strip().rstrip("`").strip()
    # Find the first { or [ and parse from there
    start = min(
        (text.find("{") if text.find("{") != -1 else len(text)),
        (text.find("[") if text.find("[") != -1 else len(text)),
    )
    text = text[start:]
    return json.loads(text)


# ─────────────────────────────────────────────────────────────────────────────
# 1. CHUNK TEXT — split large documents into pieces
# ─────────────────────────────────────────────────────────────────────────────
def chunk_text(text: str, size: int = CHUNK_SIZE) -> list[str]:
    """Split text into overlapping chunks so nothing is cut off mid-sentence."""
    text   = text.strip()
    chunks = []
    start  = 0
    while start < len(text):
        end   = start + size
        chunk = text[start:end]
        # Try to break at a sentence boundary
        if end < len(text):
            last_dot = chunk.rfind(".")
            if last_dot > size // 2:
                end   = start + last_dot + 1
                chunk = text[start:end]
        chunks.append(chunk.strip())
        start = end - 200   # 200-char overlap
    return [c for c in chunks if c]


def get_context(text: str, max_chars: int = 9000) -> str:
    """Return the first max_chars of text as context for the AI."""
    return text[:max_chars]


# ─────────────────────────────────────────────────────────────────────────────
# 2. SUMMARY
# ─────────────────────────────────────────────────────────────────────────────
def generate_summary(text: str) -> dict:
    """
    Generate a structured summary with overview, key points, and key terms.
    Returns: { overview, key_points, key_terms }
    """
    context = get_context(text)

    system = (
        "You are an expert academic tutor. Summarize study material clearly. "
        "IMPORTANT: Respond with ONLY a valid JSON object — no extra text, no markdown."
    )

    user = f"""Summarize the following study material.
Return ONLY this JSON (no extra text):
{{
  "overview": "2-3 sentence overview of the topic",
  "key_points": ["point 1", "point 2", "point 3", "up to 8 points"],
  "key_terms": [
    {{"term": "Term Name", "definition": "simple definition"}},
    {{"term": "Another Term", "definition": "simple definition"}}
  ]
}}

Study Material:
{context}"""

    raw = _call(system, user, temperature=0.2)

    try:
        return _parse_json(raw)
    except Exception:
        # Fallback: return a safe structure so the page doesn't crash
        return {
            "overview": "Summary could not be parsed. Please try again.",
            "key_points": ["Could not extract key points."],
            "key_terms": []
        }


# ─────────────────────────────────────────────────────────────────────────────
# 3. FLASHCARDS
# ─────────────────────────────────────────────────────────────────────────────
def generate_flashcards(text: str) -> list[dict]:
    """
    Extract 8-15 flashcard pairs from the document.
    Returns: [ { term, definition }, ... ]
    """
    context = get_context(text)

    system = (
        "You are a study assistant that creates flashcards. "
        "IMPORTANT: Respond with ONLY a valid JSON object — no extra text, no markdown."
    )

    user = f"""Create flashcards from the following study material.
Return ONLY this JSON (no extra text):
{{
  "flashcards": [
    {{"term": "concept or question", "definition": "clear explanation"}},
    {{"term": "another concept", "definition": "clear explanation"}}
  ]
}}
Generate 8 to 12 flashcards.

Study Material:
{context}"""

    raw = _call(system, user, temperature=0.3)

    try:
        data = _parse_json(raw)
        return data.get("flashcards", [])
    except Exception:
        return [{"term": "Error", "definition": "Could not generate flashcards. Please try again."}]


# ─────────────────────────────────────────────────────────────────────────────
# 4. QUIZ
# ─────────────────────────────────────────────────────────────────────────────
def generate_quiz(text: str, difficulty: str = "medium", num_questions: int = 5) -> list[dict]:
    """
    Generate multiple-choice quiz questions.
    Returns: [ { question, options:[4 items], correct_index, explanation }, ... ]
    """
    context = get_context(text)

    guidance = {
        "easy":   "Focus on basic definitions and simple recall.",
        "medium": "Include application of concepts and some analysis.",
        "hard":   "Deep analysis, comparisons, and edge cases."
    }

    system = (
        "You are an expert quiz maker. Create fair multiple-choice questions. "
        "IMPORTANT: Respond with ONLY a valid JSON object — no extra text, no markdown."
    )

    user = f"""Create {num_questions} multiple-choice questions from the study material.
Difficulty: {difficulty.upper()} — {guidance.get(difficulty, guidance['medium'])}

Return ONLY this JSON (no extra text):
{{
  "questions": [
    {{
      "question": "Question text here?",
      "options": ["Option A", "Option B", "Option C", "Option D"],
      "correct_index": 0,
      "explanation": "Why this answer is correct"
    }}
  ]
}}

Study Material:
{context}"""

    raw = _call(system, user, temperature=0.4)

    try:
        data = _parse_json(raw)
        return data.get("questions", [])
    except Exception:
        return []


# ─────────────────────────────────────────────────────────────────────────────
# 5. QUESTION ANSWERING (Ask a Question)
# ─────────────────────────────────────────────────────────────────────────────
def answer_question(question: str, text: str) -> dict:
    """
    Answer a student's question using the document as context.
    Returns: { answer, related_points }
    """
    context = get_context(text, max_chars=6000)

    system = (
        "You are a helpful study tutor. Answer questions based ONLY on the provided study material. "
        "If the answer is not in the material, say so clearly. "
        "IMPORTANT: Respond with ONLY a valid JSON object — no extra text, no markdown."
    )

    user = f"""Answer this question using the study material below.
Return ONLY this JSON (no extra text):
{{
  "answer": "Your detailed answer here",
  "related_points": ["related point 1", "related point 2"]
}}

Question: {question}

Study Material:
{context}"""

    raw = _call(system, user, temperature=0.2)

    try:
        return _parse_json(raw)
    except Exception:
        return {
            "answer": raw if raw else "Could not generate an answer. Please try again.",
            "related_points": []
        }
