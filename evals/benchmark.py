"""Load the fixed benchmark: 3 textbook PDFs + labelled questions.

Benchmark documents: chapters of "Computer Networks: A Systems Approach" (Peterson & Davie),
CC BY 4.0, https://book.systemsapproach.org - converted to PDF (figures omitted).
To use your OWN notes instead: put PDFs in evals/benchmark_docs/ and write golden_set.jsonl
lines like {"id": "q01", "doc": "MyNotes.pdf", "question": "...", "gold_pages": [3, 4]}.
"""
import csv
import json
import statistics
from datetime import datetime
from pathlib import Path

from study.config import DATA_DIR, RESULTS_FILE
from study.ingest import chunk_pages, extract_pdf_pages

HERE = Path(__file__).parent
DOCS_DIR = HERE / "benchmark_docs"
GOLDEN = HERE / "golden_set.jsonl"
EVAL_QDRANT = DATA_DIR / "qdrant_eval"   # kept separate from the app's own vector store


def load_golden(answerable_only=False):
    cases = [json.loads(l) for l in GOLDEN.read_text().splitlines() if l.strip()]
    return [c for c in cases if c["gold_pages"]] if answerable_only else cases


def load_docs():
    """{filename: {"doc_id": 1, "chunks": [...]}} with globally unique chunk ids."""
    docs, next_id = {}, 1
    for doc_id, path in enumerate(sorted(DOCS_DIR.glob("*.pdf")), start=1):
        chunks = []
        for c in chunk_pages(extract_pdf_pages(path)):
            chunks.append({"id": next_id, "doc_id": doc_id, **c})
            next_id += 1
        docs[path.name] = {"doc_id": doc_id, "chunks": chunks}
    return docs


def make_retriever(docs, use_vectors=True, embed_model=None, in_memory=False):
    """Builds a retriever with its own vector store and indexes the benchmark once.

    embed_model: a Hugging Face name or a local folder (e.g. a fine-tuned model); default is EMBED_MODEL.
    in_memory: keep vectors in RAM, so several models can be compared in one process.
    """
    from study.retrieval import Embedder, Retriever, VectorStore
    if not use_vectors:
        return Retriever(use_vectors=False)
    from qdrant_client import QdrantClient
    client = QdrantClient(":memory:") if in_memory else QdrantClient(path=str(EVAL_QDRANT))
    if client.collection_exists(VectorStore.COLLECTION):
        client.delete_collection(VectorStore.COLLECTION)   # rebuild: chunking may have changed
    store = VectorStore(Embedder(embed_model) if embed_model else Embedder(), client=client)
    for d in docs.values():
        store.add(d["chunks"])
    return Retriever(store=store)


# ---------------- metrics ----------------
def hit(chunk, case):
    return chunk["page"] in case["gold_pages"]


def recall_at_k(ranked, case, k):
    """1 if a chunk from a correct page is in the first k results."""
    return int(any(hit(c, case) for c in ranked[:k]))


def reciprocal_rank(ranked, case):
    """1/position of the first correct chunk: 1st -> 1.0, 2nd -> 0.5, missing -> 0."""
    for i, c in enumerate(ranked, start=1):
        if hit(c, case):
            return 1.0 / i
    return 0.0


def p95(values):
    return statistics.quantiles(values, n=20)[-1] if len(values) >= 2 else (values[0] if values else 0.0)


def mean(values):
    return float(statistics.mean(values)) if values else 0.0


PER_QUESTION = HERE / "per_question.csv"
PER_QUESTION_FIELDS = ["timestamp", "note", "embed_model", "mode", "id", "doc", "question", "gold_pages",
                       "got_pages", "first_hit_rank", "r1", "r3", "r5", "rr", "ms"]


def log_per_question(rows, note="", embed_model="", path=PER_QUESTION):
    """Append one line per (question, mode) so evals/analyze.py can see WHICH questions fail, not just how many."""
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    new_file = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=PER_QUESTION_FIELDS)
        if new_file:
            w.writeheader()
        for r in rows:
            w.writerow({"timestamp": stamp, "note": note, "embed_model": embed_model,
                        **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}})


def log_results(row):
    """Append one row to results.csv (adds new columns safely)."""
    row = {"timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
           **{k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}}
    old, fields = [], list(row)
    if RESULTS_FILE.exists():
        with open(RESULTS_FILE, newline="") as f:
            reader = csv.DictReader(f)
            old = list(reader)
            fields = list(reader.fieldnames or []) + [k for k in row if k not in (reader.fieldnames or [])]
    with open(RESULTS_FILE, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(old + [row])
