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
- Which questions and documents fail most, and which mode wins where: [docs/retrieval_comparison.md](docs/retrieval_comparison.md) (pandas analysis, `python -m evals.analyze`).

**Answers** (`python -m evals.eval_answers`) and **quiz quality** (`python -m evals.eval_quiz`) report faithfulness, hallucination rate, page accuracy, correct refusals, malformed-output rate, grounded and unique-answer rate for quiz questions, page coverage, p50/p95 latency and cost per 1,000 questions. *Fill these in from your runs.* Every run is logged to `results.csv`.

## Embedding fine-tuning
I fine-tuned the app's embedding model (BAAI/bge-small-en-v1.5) with PyTorch to see if it retrieves better on the benchmark. All numbers below are from `results.csv` (note "finetuned embeddings").

**Training data (no golden-set leakage).** For every benchmark chunk an LLM (Groq, gpt-oss-20b) wrote synthetic questions: 754 question-to-chunk pairs. A check in code compares them with all 49 golden questions (exact match and word overlap >= 0.8): 0 exact matches, 2 near-duplicates removed, so 752 pairs were used. The golden questions and their gold passages were never used for training.

**Leave-one-document-out.** Gold pages cover 252 of the 258 chunks, so a single model trained on "the other chunks" would have seen almost every answer passage. Instead I trained 3 models, each on 2 documents, and evaluated it only on the questions about the 3rd document it never saw. All 45 questions are scored this way.

| Held-out document | Train pairs | Validation pairs | Val loss, base to epoch 3 |
|---|---|---|---|
| Internetworking_IP | 414 | 48 | 0.84 to 0.24 |
| TCP_Congestion_Control | 581 | 66 | 0.65 to 0.16 |
| Transport_UDP_TCP | 356 | 39 | 0.61 to 0.18 |

Setup: in-batch-negatives contrastive loss (cross-entropy over the question-vs-chunk similarity matrix, scale 20), AdamW, learning rate 2e-5, batch size 16, 3 epochs, split by chunk with seed 42. The epoch with the lowest validation loss was kept (epoch 3 in all three). Train and validation loss per epoch are in `results.csv` (eval = finetune). Training ran on a free Colab T4 GPU (`train/colab_finetune.ipynb`); code in `train/`.

**Result on the 45 golden questions** (`python -m evals.eval_finetuned`):

| Model | Mode | Recall@1 | Recall@3 | Recall@5 | MRR | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|
| base | vector | 69% | 91% | 100% | 0.82 | 79.3 | 140.7 |
| fine-tuned | vector | 80% | 93% | 98% | 0.87 | 90.9 | 110.6 |
| base | hybrid | 73% | 91% | 96% | 0.82 | 76.3 | 103.7 |
| fine-tuned | hybrid | 78% | 91% | 98% | 0.86 | 70.0 | 103.3 |

Question by question: vector improved on 7, got worse on 3, same on 35; hybrid improved on 5, worse on 2, same on 38.

**Honest reading.** Fine-tuning moved the correct page up the ranking (Recall@1 +11 points for vector, +5 for hybrid; MRR +0.05 and +0.04), at no cost to the top-5 on balance: vector lost one question from the top 5 (q07), hybrid gained one (q40). But 45 questions is a small set, there is one training run per fold (one seed), and the training questions are LLM-written, so I treat this as a promising small gain, not a proven one. Latency differences are noise (same model size; the runs were on a busy laptop). The fine-tuned model is not the app default; the weights are not committed (`models/` is gitignored). To try it, point `EMBED_MODEL` at a local model folder.

## Screenshots
| Ask with page citations | Quiz with score card |
|---|---|
| ![Asking a question: the answer cites pages, and hovering a page badge shows the passage](docs/screenshot-ask.png) | ![Quiz results: score card, each question marked, correct answer and page shown](docs/screenshot-quiz.png) |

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
| `train/` | Synthetic question generation, leakage check, contrastive fine-tuning of the embedding model |
| `evals/` | Benchmark PDFs, labelled questions, retrieval/answer/quiz evaluations |
| `tests/` | Unit and end-to-end tests with fake models |

## Limitations and next steps
- 45 questions written by one person, so treat differences of a few points as noise. Grow the set with your own course notes.
- LLM-as-a-judge can be wrong. Spot-check verdicts by hand and report the agreement rate.
- Page labels are strict, so an answer on the next page counts as a miss.
- Scanned PDFs with no text layer need OCR (not included).
- Next: caching repeated questions, query rewriting, per-user accounts and deployment.

Benchmark text: *Computer Networks: A Systems Approach* (Peterson & Davie), CC BY 4.0. See `evals/benchmark_docs/ATTRIBUTION.md`.
