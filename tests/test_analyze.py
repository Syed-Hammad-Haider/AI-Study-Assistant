"""evals/analyze.py on tiny hand-made CSVs, so every expected number can be checked by eye."""
import pandas as pd

from evals import analyze
from evals.benchmark import PER_QUESTION_FIELDS

QUESTIONS = {
    "q1": ("CN_A.pdf", "What is a port?", "1"),
    "q2": ("CN_A.pdf", "Is TCP byte oriented?", "2|3"),
    "q3": ("CN_B.pdf", "Why do routers fragment?", "4"),
}


def per_question_rows(stamp, note, embed_model, mode, ranks):
    rows = []
    for (qid, (doc, question, gold)), rank in zip(QUESTIONS.items(), ranks):
        rows.append({"timestamp": stamp, "note": note, "embed_model": embed_model, "mode": mode, "id": qid,
                     "doc": doc, "question": question, "gold_pages": gold, "got_pages": "9", "first_hit_rank": rank,
                     "r1": int(rank == 1), "r3": int(0 < rank <= 3), "r5": int(rank > 0),
                     "rr": 1 / rank if rank else 0.0, "ms": 1.0})
    return rows


def write_per_question(path, runs):
    rows = [r for run in runs for r in per_question_rows(*run)]
    pd.DataFrame(rows, columns=PER_QUESTION_FIELDS).to_csv(path, index=False)


def results_frame():
    base = "BAAI/bge-small-en-v1.5"
    rows = [
        {"eval": "retrieval", "mode": "vector", "embed_model": base, "recall@1": .5, "mrr": .6, "note": "old", "timestamp": "2026-12-01 10:00"},
        {"eval": "retrieval", "mode": "vector", "embed_model": base, "recall@1": .7, "mrr": .8, "note": "new", "timestamp": "2026-12-02 10:00"},
        {"eval": "retrieval", "mode": "vector", "embed_model": base + "+ft(lodo)", "recall@1": .9, "mrr": .95, "note": "ft", "timestamp": "2026-12-03 10:00"},
        {"eval": "retrieval", "mode": "bm25", "embed_model": None, "recall@1": .4, "mrr": .5, "note": "bm", "timestamp": "2026-12-02 10:00"},
        {"eval": "retrieval", "mode": "old_first_9000", "embed_model": None, "recall@1": None, "mrr": None, "note": "x", "timestamp": "2026-12-02 10:00"},
        {"eval": "finetune", "mode": "train", "embed_model": base, "recall@1": None, "mrr": None, "note": "train", "timestamp": "2026-12-03 10:00"},
    ]
    columns = ["timestamp", "eval", "note", "mode", "embed_model", "recall@1", "recall@3", "recall@5", "mrr",
               "p50_ms", "p95_ms"]
    return pd.DataFrame(rows).reindex(columns=columns)


def test_latest_results_keeps_the_newest_row_per_mode_and_variant():
    latest = analyze.latest_results(results_frame())
    assert list(zip(latest["variant"], latest["mode"])) == [("base", "bm25"), ("base", "vector"), ("fine-tuned", "vector")]
    assert latest.loc[(latest["variant"] == "base") & (latest["mode"] == "vector"), "note"].item() == "new"


def test_question_types_come_from_the_first_word():
    kinds = {q: analyze.question_type(q) for q in
             ["What is a port?", "How does TCP open?", "Why is UDP simple?", "Is TCP byte oriented?",
              "Does UDP check data?", "Explain slow start.", "Which field limits speed?", "Slow start?"]}
    assert list(kinds.values()) == ["what", "how", "why", "yes/no", "yes/no", "explain/describe",
                                    "which/when/where/who", "other"]


def test_only_the_newest_run_of_each_mode_is_analysed(tmp_path):
    path = tmp_path / "pq.csv"
    write_per_question(path, [("2026-12-01 10:00", "old", "", "vector", [0, 0, 0]),
                              ("2026-12-02 10:00", "new", "", "vector", [1, 2, 0]),
                              ("2026-12-02 10:00", "new", "", "bm25", [1, 1, 1])])
    df = analyze.load_per_question(path)
    assert set(df["note"]) == {"new"} and len(df) == 6
    first = df[df["id"] == "q2"].iloc[0]
    assert (first["doc_short"], first["qtype"], first["gold_span"]) == ("A", "yes/no", "2+ gold pages")
    assert df[df["id"] == "q1"].iloc[0]["gold_span"] == "1 gold page"


def test_miss_table_lists_only_questions_some_mode_misses(tmp_path):
    path = tmp_path / "pq.csv"
    write_per_question(path, [("2026-12-02 10:00", "n", "", "bm25", [1, 0, 1]),
                              ("2026-12-02 10:00", "n", "", "vector", [1, 2, 1])])
    misses = analyze.miss_table(analyze.load_per_question(path))
    assert list(misses["id"]) == ["q2"]
    assert (misses.loc[0, "bm25"], misses.loc[0, "vector"]) == (0, 2)


def test_rate_by_and_winners_per_slice(tmp_path):
    path = tmp_path / "pq.csv"
    write_per_question(path, [("2026-12-02 10:00", "n", "", "bm25", [1, 0, 2]),
                              ("2026-12-02 10:00", "n", "", "vector", [1, 2, 2])])
    latest = analyze.load_per_question(path)
    r1 = analyze.rate_by(latest, "doc_short", "r1")
    assert r1.loc["A", "n"] == 2 and r1.loc["A", "bm25"] == 0.5 and r1.loc["A", "vector"] == 0.5
    assert r1.loc["B", "n"] == 1 and r1.loc["B", "bm25"] == 0.0
    won = analyze.winners(latest, "doc_short")
    assert won.loc["A", "best_mode(s)"] == "vector"          # rank 2 beats a miss
    assert won.loc["B", "best_mode(s)"] == "bm25 = vector"   # exact tie is reported as a tie


def test_paired_change_counts_better_worse_and_same(tmp_path):
    path = tmp_path / "pq.csv"
    ft = "BAAI/bge-small-en-v1.5+ft(lodo)"
    write_per_question(path, [("2026-12-02 10:00", "base", "BAAI/bge-small-en-v1.5", "vector", [2, 1, 0]),
                              ("2026-12-03 10:00", "ft", ft, "vector", [1, 3, 0])])
    change = analyze.paired_change(analyze.load_per_question(path))
    row = change.iloc[0]
    assert (row["mode"], row["questions"], row["better"], row["worse"], row["same"]) == ("vector", 3, 1, 1, 1)


def test_markdown_table_and_full_report_are_written(tmp_path):
    md = analyze.to_markdown(pd.DataFrame({"mode": ["bm25"], "r1": [0.5]}))
    assert md.splitlines() == ["| mode | r1 |", "|---|---|", "| bm25 | 0.50 |"]
    pq, out = tmp_path / "pq.csv", tmp_path / "docs" / "report.md"
    write_per_question(pq, [("2026-12-02 10:00", "n", "", "bm25", [1, 0, 1]),
                            ("2026-12-02 10:00", "n", "", "vector", [1, 2, 1])])
    results_frame().to_csv(tmp_path / "results.csv", index=False)
    analyze.main(tmp_path / "results.csv", pq, out)
    text = out.read_text(encoding="utf-8")
    assert "# Retrieval comparison" in text and "Best mode (by MRR) per document" in text
    assert "within noise" in text
