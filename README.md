# 🎓 AI Study Assistant: grounded RAG over your own notes

Upload lecture notes (PDF or text) and get **answers with page citations**, plus summaries, flashcards and quizzes built from the **whole document**, not just the first few pages. Everything is measured with a labelled evaluation benchmark.

```mermaid
flowchart LR
  U[PDF / text] --> P[Pages] --> C[~900-char chunks<br/>with page numbers]
  C --> S[(SQLite)]
  C --> V[(Qdrant vectors<br/>bge-small)]
  Q[Question] --> B[BM25 keywords]
  Q --> E[Vector search]
  B --> F[RRF fusion] --> R[Cross-encoder rerank<br/>top 5]
  E --> F
  R --> L[Llama 3.3 via Groq<br/>JSON + Pydantic]
  L --> G[Citation check in code] --> A["Answer [p. 12]"]
```

## Why the rewrite: measured
The original version sent only the **first 9,000 characters** of a document to the AI. On the benchmark below, that context contained the answer for only **20%** of questions. With page-level retrieval, a correct page appears in the top 5 results for **93%** of questions, using keyword search alone.

## Benchmark results
Benchmark: 3 textbook chapters (TCP/UDP, IP, TCP congestion control, 45 pages), **45 questions labelled with the page(s) that answer them**, plus 4 questions the notes cannot answer. See `evals/`.

**Retrieval** (`python -m evals.eval_retrieval`, no API key):

| Mode | Recall@1 | Recall@5 | MRR | p95 ms |
|---|---|---|---|---|
| Original app (first 9k chars) | n/a | 20%* | n/a | n/a |
| BM25 (keywords) | 78% | 93% | 0.84 | 5.0 |
| Vector (meaning) | 69% | 100% | 0.82 | 58.2 |
| **Hybrid (RRF), default** | 73% | 96% | 0.82 | 35.2 |
| Hybrid + rerank | 78% | 96% | 0.84 | 915.2 |

\*Share of questions whose answer page was inside the text the original app could see.
All four modes come from one run (`results.csv`, note "final: all modes").

### Findings
- Vector search found a correct page in the top 5 for 45/45 questions; hybrid 43/45.
- The cross-encoder reranker added ~780 ms per search (p50 783 ms vs 30 ms for hybrid) with no gain on this benchmark beyond noise: the same Recall@5 as hybrid, and the same Recall@1 as plain BM25. So hybrid is the default (`RETRIEVAL_MODE=hybrid`); the reranker stays available as `hybrid_rerank`.
- 45 questions is a small set: differences of 1-2 questions are within noise.

**Answers** (`python -m evals.eval_answers`) and **quiz quality** (`python -m evals.eval_quiz`) report faithfulness, hallucination rate, page accuracy, correct refusals, malformed-output rate, grounded and unique-answer rate for quiz questions, page coverage, p50/p95 latency and cost per 1,000 questions. *Fill these in from your runs.* Every run is logged to `results.csv`.

## Screenshots
| Ask with page citations | Quiz with score card |
|---|---|
| ![Asking a question: the answer cites pages, and hovering a page badge shows the passage](docs/screenshot-ask.png) | ![Quiz results: score card, each question marked, correct answer and page shown](docs/screenshot-quiz.png) |

![Demo: upload a PDF, ask a question, take a quiz](docs/demo.gif)

## Features
- **Ask a question:** hybrid search inside that document. The answer must cite sources, and the code drops any citation to a source that doesn't exist. With no support it says *"I couldn't find this in your notes."* The UI shows page badges, and you can hover to see the passage.
- **Summary, flashcards, quiz:** built from chunks spread across the **entire** document, or from a topic you choose. Each item links back to its page.
- **Strict outputs:** Pydantic schemas (for example exactly 4 different quiz options and a valid answer index), with one automatic retry on malformed JSON.
- **Safe by default:** the API key comes only from `.env`, filenames are sanitized, and AI text is never inserted as HTML.
- **Graceful fallback:** if the embedding models aren't available (`USE_VECTORS=0`), the app runs on keyword search.

## Run it
```bash
python -m venv venv
venv\Scripts\activate                 # Windows  (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
copy .env.example .env                # Mac/Linux: cp .env.example .env  -> paste your Groq key
python app.py                         # http://127.0.0.1:5000
pytest -q                             # offline: fake models, no API key
python -m evals.eval_retrieval --verbose
python -m evals.eval_answers --limit 10
python -m evals.eval_quiz
```
If you used the old version, delete the old `study_assistant.db`, because the database schema changed.

## Project structure
| Path | Purpose |
|---|---|
| `app.py`, `routes.py`, `models.py`, `templates/`, `static/` | Flask web app, SQLite tables (documents, chunks, flashcards, quizzes) |
| `title_utils.py` | Automatic document titles: PDF metadata, first-page heading, short AI title, then filename |
| `friendly_errors.py` | Turns AI service errors (rate limits, bad key, offline) into plain messages |
| `study/ingest.py` | PDF -> pages -> chunks with page numbers |
| `study/retrieval.py` | BM25, Qdrant vector search, RRF fusion, cross-encoder reranker |
| `study/llm.py` | Groq client from env, JSON mode + Pydantic validation + retry, token and cost tracking |
| `study/features.py` | Cited Q&A, summary, flashcards, quiz |
| `evals/` | Benchmark PDFs, labelled questions, retrieval/answer/quiz evaluations |
| `tests/` | Unit and end-to-end tests with fake models |

## Limitations and next steps
- 45 questions written by one person, so treat differences of a few points as noise. Grow the set with your own course notes.
- LLM-as-a-judge can be wrong. Spot-check verdicts by hand and report the agreement rate.
- Page labels are strict, so an answer on the next page counts as a miss.
- Scanned PDFs with no text layer need OCR (not included).
- Next: caching repeated questions, query rewriting, per-user accounts and deployment.

Benchmark text: *Computer Networks: A Systems Approach* (Peterson & Davie), CC BY 4.0. See `evals/benchmark_docs/ATTRIBUTION.md`.
