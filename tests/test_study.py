"""Run:  pytest -q      (no internet, no API key, no model downloads needed)"""
import io
from pathlib import Path

import pytest

from study import features, llm
from study.ingest import chunk_pages, extract_pdf_pages, split_text, text_to_pages
from study.retrieval import rrf_fuse
from tests.fakes import fake_llm, fake_retriever

BENCH = Path(__file__).resolve().parent.parent / "evals" / "benchmark_docs"
CHUNKS = [
    {"id": 1, "doc_id": 7, "page": 1, "text": "UDP is a simple demultiplexer with no reliability or flow control."},
    {"id": 2, "doc_id": 7, "page": 4, "text": "TCP establishes a connection with a three-way handshake using SYN and ACK."},
    {"id": 3, "doc_id": 7, "page": 9, "text": "The advertised window lets the receiver limit how fast the sender transmits."},
]


# ingest
def test_pdf_pages_keep_real_page_numbers():
    pages = extract_pdf_pages(BENCH / "CN_TCP_Congestion_Control.pdf")
    assert pages[0][0] == 1 and len(pages) >= 5
    chunks = chunk_pages(pages)
    assert {c["page"] for c in chunks} == {p for p, _ in pages}  # every page is covered, not just the start


def test_split_text_overlaps_and_limits_size():
    text = ". ".join(f"Sentence number {i} talks about networking" for i in range(80)) + "."
    pieces = split_text(text, size=300, overlap=50)
    assert len(pieces) > 3 and all(len(p) <= 300 for p in pieces)


def test_text_without_pages_becomes_sections():
    pages = text_to_pages("\n\n".join("para " + "x" * 900 for _ in range(10)), size=3000)
    assert [p for p, _ in pages] == list(range(1, len(pages) + 1)) and len(pages) >= 3


# retrieval
def test_rrf_prefers_chunks_found_by_both():
    a, b, c = CHUNKS
    assert rrf_fuse([[(a, 9), (b, 5)], [(b, .9), (c, .8)]])[0][0]["id"] == 2


@pytest.mark.parametrize("mode", ["bm25", "vector", "hybrid", "hybrid_rerank"])
def test_every_mode_searches_only_inside_the_document(mode):
    r = fake_retriever()
    other = [{"id": 99, "doc_id": 8, "page": 1, "text": "TCP three-way handshake SYN ACK in another document"}]
    r.index(CHUNKS + other)
    results, info = r.search("How does the TCP handshake work with SYN?", 7, CHUNKS, mode=mode, k=2)
    assert results[0][0]["id"] == 2 and all(c["doc_id"] == 7 for c, _ in results)
    assert info["mode_used"] == mode


def test_falls_back_to_keywords_when_vectors_unavailable():
    from study.retrieval import Retriever
    r = Retriever(use_vectors=False)
    results, info = r.search("TCP handshake", 7, CHUNKS, mode="hybrid_rerank")
    assert info["mode_used"] == "bm25" and results[0][0]["id"] == 2


# generation guardrails
def test_answer_cites_real_pages_and_drops_fake_citations():
    out = features.answer_question("How does TCP connect?", 7, CHUNKS, fake_retriever_indexed(),
                                   client=fake_llm({"answer": "With a three-way handshake [1].", "citations": [1, 8]}))
    assert out["pages"] == [4] and out["dropped_citations"] == [8]


def test_answer_without_citations_becomes_not_found():
    out = features.answer_question("What is BGP?", 7, CHUNKS, fake_retriever_indexed(),
                                   client=fake_llm({"answer": "BGP is a routing protocol.", "citations": []}))
    assert out["answer"] == features.NOT_FOUND and out["pages"] == []


def test_malformed_json_is_retried_once_then_rejected():
    calls = []
    def reply(kwargs):
        calls.append(1)
        return "not json"
    obj, stats = llm.call_json("s", "u", features.CitedAnswer, client=fake_llm(reply))
    assert obj is None and stats.attempts == 2 and stats.malformed == 2 and len(calls) == 2


def test_quiz_rejects_bad_questions():
    good = {"question": "What starts a TCP connection?", "options": ["SYN", "FIN", "RST", "URG"],
            "correct_index": 0, "explanation": "SYN starts it", "source": 2}
    bad = {**good, "options": ["SYN", "SYN", "FIN", "RST"]}            # duplicate options
    with pytest.raises(Exception):
        features.Quiz.model_validate({"questions": [bad]})
    qs = features.generate_quiz(7, CHUNKS, client=fake_llm({"questions": [good]}), num_questions=1)
    assert qs[0]["page"] == 4 and "handshake" in qs[0]["source_text"]


def test_summary_spreads_across_whole_document():
    many = [{"id": i, "doc_id": 1, "page": i // 3 + 1, "text": "x" * 900} for i in range(100)]
    picked = features.spread_chunks(many, budget=9000)
    assert picked[0]["page"] == 1 and picked[-1]["page"] >= 30   # reaches the END, not only the start


def fake_retriever_indexed():
    r = fake_retriever()
    r.index(CHUNKS)
    return r


# the Flask app end to end
def test_app_upload_ask_and_quiz(client, monkeypatch):
    pdf = (BENCH / "CN_TCP_Congestion_Control.pdf").read_bytes()
    r = client.post("/upload", data={"title": "TCP CC", "file": (io.BytesIO(pdf), "tcp.pdf")},
                    content_type="multipart/form-data")
    assert r.status_code == 302
    doc_id = int(r.headers["Location"].rstrip("/").split("/")[-1])

    def reply(kwargs):
        system = kwargs["messages"][0]["content"]
        if "multiple-choice" in system:
            return {"questions": [{"question": "What does slow start do?", "options": ["a", "b", "c", "d"],
                                   "correct_index": 1, "explanation": "e", "source": 1}]}
        return {"answer": "It halves the window [1].", "citations": [1]}
    monkeypatch.setattr(llm, "_client", fake_llm(reply))

    a = client.post(f"/ask/{doc_id}", json={"question": "What happens to CongestionWindow after a timeout?"}).get_json()
    assert a["answer"].endswith("[1].") and a["sources"][0]["page"] >= 1
    q = client.post(f"/quiz/{doc_id}", data={"difficulty": "easy", "num_questions": "3"})
    assert q.status_code == 200 and b"What does slow start do?" in q.data
    assert client.post(f"/document/{doc_id}/delete").status_code == 302


def test_default_mode_is_hybrid_and_rerank_stays_available(monkeypatch):
    import importlib
    import study.config
    monkeypatch.delenv("RETRIEVAL_MODE", raising=False)
    importlib.reload(study.config)
    assert study.config.DEFAULT_MODE == "hybrid"
    r = fake_retriever_indexed()
    _, info = r.search("How does the TCP handshake work?", 7, CHUNKS)
    assert info["mode_used"] == "hybrid"
    _, info = r.search("How does the TCP handshake work?", 7, CHUNKS, mode="hybrid_rerank")
    assert info["mode_used"] == "hybrid_rerank"
