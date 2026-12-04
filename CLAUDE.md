# CLAUDE.md: context for Claude Code in this repo

## What this project is
AI Study Assistant: a Flask app where a student uploads lecture notes (PDF or text) and gets answers with page citations, plus summaries, flashcards and quizzes. It's being rebuilt from a simple "send the first 9,000 characters to the LLM" app into a grounded RAG system with a measured evaluation benchmark. It's a portfolio project for Summer 2027 US AI-engineering internship applications, so **measured results and clean engineering matter more than features**.

Owner: Syed Hammad Haider, 3rd year Computer Science student (FAST-NUCES Karachi). Keep explanations simple and clear.

## Architecture
- `app.py`, `routes.py`, `models.py`, `templates/`: Flask, SQLite (Document, Chunk, Flashcard, QuizQuestion, QuizSession).
- `study/ingest.py`: PDF -> pages (pdfplumber) -> ~900-char chunks that never cross pages, so citations are exact.
- `study/retrieval.py`: modes `bm25`, `vector` (bge-small + local Qdrant, filtered by doc_id), `hybrid` (RRF), `hybrid_rerank` (cross-encoder). Falls back to bm25 if the vector models are unavailable.
- `study/llm.py`: Groq via the OpenAI SDK. Key only from env. JSON mode + Pydantic validation + one retry. Tracks tokens and cost.
- `study/features.py`: cited Q&A (citations enforced in code, plus a "not found" path), plus summary, flashcards and quiz built from chunks spread across the whole document or retrieved for a topic.
- `evals/`: benchmark = 3 CC BY textbook PDFs (Computer Networks), `golden_set.jsonl` (45 page-labelled questions + 4 unanswerable). Scripts:
  - `eval_retrieval` (no key)
  - `eval_answers` (LLM judge)
  - `eval_quiz`

  Every run appends to `results.csv`.
- `tests/`: pytest with fake models (`tests/fakes.py`), offline.

## Commands
```
venv\Scripts\activate
pytest -q                                   # must stay green (15 tests)
python app.py                               # http://127.0.0.1:5000
python -m evals.eval_retrieval --verbose --note "<what changed>"
python -m evals.eval_answers --limit 10 --note "<what changed>"
python -m evals.eval_quiz --note "<what changed>"
```

## Rules
- **Never** put API keys or secrets in code, and never commit `.env`. Read keys with `os.environ` / `.env`.
- Never invent or estimate metrics. Numbers for the README or resume come only from `results.csv` runs.
- One change per experiment: run the evals before and after, and label each run with `--note`.
- Keep `pytest -q` green. Add a test for every bug fix or new feature.
- Don't change `evals/golden_set.jsonl` to make scores look better. Only fix labels that are genuinely wrong, and say so in the commit message.
- AI-generated text must never be inserted into HTML unescaped (use `textContent` or Jinja autoescape).
- Explain changes in plain language. The owner is learning these concepts (see `LEARN.md`).

## Status (Dec 2026)
- Measured: keyword search (bm25) Recall@5 = 93%, Recall@1 = 78%, MRR = 0.84 on 45 questions. The original app's first-9,000-character context covered only 20% of answers.
- Not yet run: the vector, hybrid and hybrid_rerank modes, eval_answers and eval_quiz (these need local model downloads and a Groq key).
- Old Groq key was exposed in git history, so it must be rotated at console.groq.com.

## Next steps
1. Run all evals and fill in the README results table.
2. Pick the weakest metric, make one change, then re-measure.
3. Deploy (Docker + AWS) and add a demo GIF to the README.
