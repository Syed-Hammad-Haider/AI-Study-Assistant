"""The scoring code shared by eval_retrieval.py and the fine-tuning comparison, and the per-question log."""
import csv

from evals.benchmark import PER_QUESTION_FIELDS, log_per_question
from evals.eval_retrieval import score_cases, summarize
from study.retrieval import Retriever

CHUNKS = [
    {"id": 1, "doc_id": 1, "page": 1, "idx": 0, "text": "UDP is a simple demultiplexer with no reliability."},
    {"id": 2, "doc_id": 1, "page": 2, "idx": 0, "text": "TCP opens a connection with a three-way handshake using SYN and ACK."},
    {"id": 3, "doc_id": 1, "page": 3, "idx": 0, "text": "The advertised window limits how fast the sender transmits."},
]
DOCS = {"notes.pdf": {"doc_id": 1, "chunks": CHUNKS}}
CASES = [
    {"id": "q1", "doc": "notes.pdf", "question": "How does the TCP handshake use SYN?", "gold_pages": [2]},
    {"id": "q2", "doc": "notes.pdf", "question": "What does the advertised window limit?", "gold_pages": [1, 3]},
]


def test_score_cases_gives_one_row_per_question_with_the_metrics():
    rows = score_cases(Retriever(use_vectors=False), DOCS, CASES, "bm25")
    assert [r["id"] for r in rows] == ["q1", "q2"]
    first = rows[0]
    assert first["first_hit_rank"] == 1 and first["r1"] == first["r3"] == first["r5"] == 1 and first["rr"] == 1.0
    assert first["gold_pages"] == "2" and first["got_pages"].split("|")[0] == "2"
    assert rows[1]["gold_pages"] == "1|3" and rows[1]["first_hit_rank"] in (1, 2, 3)
    assert all(r["mode"] == "bm25" and r["ms"] >= 0 for r in rows)


def test_a_question_with_no_correct_page_in_the_top_results_scores_zero():
    miss = [{"id": "q9", "doc": "notes.pdf", "question": "How does UDP checksum work?", "gold_pages": [99]}]
    row = score_cases(Retriever(use_vectors=False), DOCS, miss, "bm25")[0]
    assert (row["first_hit_rank"], row["r1"], row["r5"], row["rr"]) == (0, 0, 0, 0.0)


def test_summarize_averages_the_rows_into_one_results_row():
    rows = [{"mode": "vector", "r1": 1, "r3": 1, "r5": 1, "rr": 1.0, "ms": 10.0},
            {"mode": "vector", "r1": 0, "r3": 1, "r5": 1, "rr": 0.5, "ms": 30.0}]
    out = summarize(rows, note="demo", embed_model="m")
    assert out["mode"] == "vector" and out["n"] == 2 and out["note"] == "demo" and out["embed_model"] == "m"
    assert (out["recall@1"], out["recall@3"], out["recall@5"], out["mrr"]) == (0.5, 1.0, 1.0, 0.75)
    assert out["p50_ms"] == 20.0


def test_per_question_log_appends_and_writes_the_header_once(tmp_path):
    path = tmp_path / "per_question.csv"
    rows = score_cases(Retriever(use_vectors=False), DOCS, CASES, "bm25")
    log_per_question(rows, note="run A", embed_model="", path=path)
    log_per_question(rows, note="run B", embed_model="m", path=path)
    with open(path, newline="") as f:
        lines = list(csv.DictReader(f))
    assert list(lines[0]) == PER_QUESTION_FIELDS
    assert [r["note"] for r in lines] == ["run A", "run A", "run B", "run B"]
    assert lines[2]["embed_model"] == "m" and lines[0]["id"] == "q1"
