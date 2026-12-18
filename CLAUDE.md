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
pytest -q                                   # must stay green (81 tests, ~1 min; 1 slow test is skipped)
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
- Measured retrieval, all modes, 45 questions (results.csv, note "final: all modes"):
  - bm25: Recall@1 78%, Recall@5 93%, MRR 0.84, p95 5 ms
  - vector: Recall@1 69%, Recall@5 100% (45/45), MRR 0.82, p95 58 ms
  - hybrid: Recall@1 73%, Recall@5 96% (43/45), MRR 0.82, p95 35 ms
  - hybrid_rerank: Recall@1 78%, Recall@5 96%, MRR 0.84, p95 915 ms
  - The original app's first-9,000-character context covered only 20% of answers.
- Default retrieval mode is now `hybrid`: the reranker added ~780 ms per search with no gain beyond noise. Differences of 1-2 questions out of 45 are noise.
- Not yet run: eval_answers and eval_quiz (these need a Groq key).
- Old Groq key was exposed in git history, so it must be rotated at console.groq.com.

- Embedding fine-tuning (leave-one-document-out, 752 LLM-written pairs, never golden questions; results.csv note "finetuned embeddings"): vector R@1 69%->80%, MRR 0.82->0.87; hybrid R@1 73%->78%, MRR 0.82->0.86. Small set, one seed: a promising small gain, not the default. Code in `train/`, `evals/eval_finetuned.py`, `evals/analyze.py`; weights in gitignored `models/`.

## Next steps
1. Run eval_answers and eval_quiz and fill in the README (retrieval is done).
2. Pick the weakest metric, make one change, then re-measure.
3. Deploy (Docker + AWS) and add a demo GIF to the README.
