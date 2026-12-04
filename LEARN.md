# How this project works, in easy words

## The big picture
Think of a smart study partner who has read your notes:
1. **Ingest:** cut the notes into small cards, each labelled with its page.
2. **Retrieve:** when you ask something, pull out the 5 most useful cards.
3. **Generate:** answer using only those cards, and say which page each fact is from.
4. **Evaluate:** give the system a test with known answers, and score it.

**What was wrong before:** the old app sent only the **first 9,000 characters** (about 4 pages) to the AI. On our test, the answer was inside those pages for just **20%** of questions. Everything after page 4 was invisible.

---

## 1. Ingest (`study/ingest.py`)
- **Pages:** `pdfplumber` reads the PDF page by page, so we always know the page number. Pasted text has no pages, so it gets numbered "sections" of about 3,000 characters.
- **Chunks:** each page is cut into pieces of about 900 characters, ending at a full stop when possible.
- **Overlap (150 characters):** the end of one chunk is repeated at the start of the next, so a sentence on the cut isn't lost.
- **Chunks never cross pages,** so a citation like "p. 12" is always exact.
- Chunks are saved in SQLite (the `Chunk` table) when you upload.

## 2. Retrieve (`study/retrieval.py`)
**BM25 (keyword search).** It scores a chunk by how many of the question's words it contains. Rare words count more ("handshake" means more than "TCP", which is everywhere), and short chunks count more than long ones. It's great for exact terms like "TIME_WAIT", but weak when you use different words than the notes.

**Embeddings (meaning search).** A small free AI model (`bge-small`) turns text into 384 numbers, a **vector**. Similar meaning gives similar numbers. So "how does the receiver slow down the sender?" can find the "flow control" section without sharing words.
- **Qdrant** is a vector database. It stores every chunk's vector, plus which document it belongs to, so a search only looks inside the notes you're studying.

**Hybrid + RRF (Reciprocal Rank Fusion).** We run both searches and merge the two ranked lists. Their scores can't be compared (BM25 gives 14.2, vectors give 0.81), so RRF uses only **positions**: each list gives a chunk `1 / (60 + position)` points. Chunks that both methods like end up on top.

**Reranker (cross-encoder).** The first searches look at the question and the chunk separately. A cross-encoder reads them **together**, like a teacher checking "does this paragraph really answer this?". It's more accurate but slower, so it only re-checks the top 20 and keeps 5.

**Fallback:** if the vector models aren't installed or can't load, the app quietly uses keyword search instead of crashing.

## 3. Generate (`study/llm.py`, `study/features.py`)
- **The API key comes from `.env` only.** The old code had the key typed into the file, and it was public on GitHub.
- **JSON mode + Pydantic:** the AI must reply in an exact shape. Pydantic is a strict form-checker. For example, a quiz question must have exactly 4 *different* options and an answer index from 0 to 3. If the reply breaks the rules, we tell the AI what was wrong and retry once. If it fails again, we show an error instead of garbage.
- **Citations, enforced in code:** sources are numbered [1] to [5] with their pages, and the AI must cite them.
  - Our code deletes citations to sources that don't exist, like [9].
  - An answer with no valid citation becomes "I couldn't find this in your notes."
  - A prompt is a request. Code is a guarantee.
- **Summary, flashcards and quiz use the whole document:** `spread_chunks` picks chunks evenly from beginning to end, within a size budget. If you give a topic, they use search to focus on it.
- **Cost and speed:** every AI reply reports its tokens. Tokens × price = cost. We also time each step.

## 4. The web app (`app.py`, `routes.py`, `templates/`)
- Same Flask app as before. Now it stores chunks, indexes them on upload and shows **page badges** on answers. Hover a badge to see the exact passage.
- **Security fixes:**
  - Uploaded filenames are cleaned with `secure_filename`.
  - AI text is shown with `textContent`, never as HTML, so a malicious PDF can't inject code into the page.

## 5. Evaluate (`evals/`), the part that gets attention
**Benchmark:** 3 chapters of an open Computer Networks textbook (45 pages) plus `golden_set.jsonl`, with 45 questions each labelled with the page(s) that answer it, and 4 questions the notes **can't** answer.

| Script | Needs API key? | Measures |
|---|---|---|
| `eval_retrieval.py` | No | **Recall@k:** is a correct page in the top k? **MRR:** how high is it? Latency. Plus the old app's 20% coverage |
| `eval_answers.py` | Yes | **Faithfulness / hallucination:** a judge AI checks every claim against the cited text. **Page accuracy**, **correct refusals**, malformed rate, latency, **cost per 1,000** |
| `eval_quiz.py` | Yes | **Grounded:** the marked answer is supported by its page. **Unique:** only one option is correct. **Page coverage**, valid-format rate |

**LLM-as-a-judge:** a second AI call grades the first. It's fast but not perfect, so check about 10 verdicts yourself and note how often you agree. Interviewers love that detail.

**results.csv:** every run adds a row with the date and your `--note`. That's your experiment log and your proof.

## 6. Tests (`tests/`)
15 automatic checks that run in about 2 seconds with no internet. Fake models stand in for the real ones. They check things like:
- every PDF page is chunked
- searches never leak into another document
- fake citations get dropped
- broken JSON gets retried
- duplicate quiz options are rejected
- the whole upload → ask → quiz → delete flow works

---

## Your resume story (use YOUR numbers)
1. `python -m evals.eval_retrieval`: compare the 4 search modes.
2. `python -m evals.eval_answers` and `python -m evals.eval_quiz`: answer and quiz quality.
3. Improve one thing (chunk size, the mode, a prompt), rerun with `--note`, and compare.

Example bullet, to fill in with your measured values: *"Rebuilt an AI study assistant into a grounded RAG system (BM25 + bge embeddings in Qdrant + cross-encoder reranking, Pydantic-validated outputs). Raised answer coverage from **20%** to **X%** Recall@5 on a 45-question labelled benchmark, with **Y%** faithfulness and page-level citations."*

## Interview questions to practise
- Why did the old version fail on long notes? *(First 9,000 characters only: 20% coverage.)*
- Why hybrid instead of only embeddings? *(Exact terms vs meaning. Show your table.)*
- Why RRF instead of adding scores? *(Different scales.)*
- Why rerank only 20? *(Accuracy vs speed.)*
- How do you stop hallucinations? *(Citations enforced in code, a refusal path, and measured faithfulness.)*
- What are the weaknesses of your evaluation? *(Small set, written by one person, an imperfect judge, strict page labels.)*
