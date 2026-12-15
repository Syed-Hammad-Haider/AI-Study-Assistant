"""Evaluate SEARCH only: free, no API key, ~1-2 minutes.

For each labelled question we know which page(s) answer it. For each search mode:
  Recall@1/@3/@5 - how often a correct page is in the top 1 / 3 / 5 chunks
  MRR            - how high the first correct chunk appears (1.0 = always first)
  p50/p95 ms     - typical and slowest-5% search time

Run:  python -m evals.eval_retrieval
      python -m evals.eval_retrieval --modes bm25 --verbose
      python -m evals.eval_retrieval --note "chunk 600"     (labels the row in results.csv)
"""
import argparse
import statistics

from evals.benchmark import (load_docs, load_golden, log_per_question, log_results, make_retriever, mean, p95,
                             recall_at_k, reciprocal_rank)
from study.config import CHUNK_CHARS, EMBED_MODEL
from study.retrieval import MODES


def old_app_coverage(docs, cases, max_chars=9000):
    """The ORIGINAL app sent only the first 9,000 characters to the AI. How many answers were even visible?"""
    seen = []
    for case in cases:
        chunks, used, visible = docs[case["doc"]]["chunks"], 0, set()
        for c in chunks:
            if used >= max_chars:
                break
            visible.add(c["page"])
            used += len(c["text"])
        seen.append(int(any(p in visible for p in case["gold_pages"])))
    return mean(seen)


def score_cases(retriever, docs, cases, mode):
    """Search every question with one mode; return one dict of metrics per question.

    Shared by this script and by evals/eval_finetuned.py, so the base and the fine-tuned
    embedding model are always scored by exactly the same code.
    """
    rows = []
    for case in cases:
        d = docs[case["doc"]]
        results, info = retriever.search(case["question"], d["doc_id"], d["chunks"], mode=mode, k=5)
        ranked = [c for c, _ in results]
        first_hit = next((i for i, c in enumerate(ranked, start=1) if c["page"] in case["gold_pages"]), 0)
        rows.append({"mode": info["mode_used"], "id": case["id"], "doc": case["doc"], "question": case["question"],
                     "gold_pages": "|".join(map(str, case["gold_pages"])),
                     "got_pages": "|".join(str(c["page"]) for c in ranked), "first_hit_rank": first_hit,
                     "r1": recall_at_k(ranked, case, 1), "r3": recall_at_k(ranked, case, 3),
                     "r5": recall_at_k(ranked, case, 5), "rr": reciprocal_rank(ranked, case), "ms": info["ms"]})
    return rows


def summarize(rows, note="", embed_model=""):
    """Collapse per-question rows into the one row that goes to results.csv."""
    return {"eval": "retrieval", "note": note, "mode": rows[-1]["mode"], "n": len(rows),
            "chunk_chars": CHUNK_CHARS, "embed_model": embed_model,
            "recall@1": mean([r["r1"] for r in rows]), "recall@3": mean([r["r3"] for r in rows]),
            "recall@5": mean([r["r5"] for r in rows]), "mrr": mean([r["rr"] for r in rows]),
            "p50_ms": statistics.median([r["ms"] for r in rows]), "p95_ms": p95([r["ms"] for r in rows])}


def evaluate(modes, note="", verbose=False):
    docs, cases = load_docs(), load_golden(answerable_only=True)
    needs_vectors = any(m != "bm25" for m in modes)
    retriever = make_retriever(docs, use_vectors=needs_vectors)
    rows = []
    for mode in modes:
        per_question = score_cases(retriever, docs, cases, mode)
        row = summarize(per_question, note, EMBED_MODEL if needs_vectors else "")
        rows.append(row)
        log_results(row)
        log_per_question(per_question, note, row["embed_model"])
        misses = [f'{r["id"]} {r["question"][:55]:55} gold {r["gold_pages"].split("|")} got {r["got_pages"].split("|")}'
                  for r in per_question if not r["r5"]]
        if verbose and misses:
            print(f"\n{mode}: missed {len(misses)}")
            print("\n".join("  " + x for x in misses))
    print(f"\n{'mode':15}{'R@1':>7}{'R@3':>7}{'R@5':>7}{'MRR':>7}{'p50 ms':>9}{'p95 ms':>9}")
    for r in rows:
        print(f"{r['mode']:15}{r['recall@1']:7.0%}{r['recall@3']:7.0%}{r['recall@5']:7.0%}"
              f"{r['mrr']:7.2f}{r['p50_ms']:9.1f}{r['p95_ms']:9.1f}")
    old = old_app_coverage(docs, cases)
    log_results({"eval": "retrieval", "note": "original app: first 9000 chars only", "mode": "old_first_9000",
                 "n": len(cases), "recall@5": old})
    print(f"{'old app*':15}{'':14}{old:7.0%}")
    print(f"\n* the original version only sent the first 9,000 characters to the AI: answers it could even see.")
    print(f"{rows[0]['n']} questions over {len(docs)} documents. Rows added to results.csv")
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", default=MODES, choices=MODES)
    ap.add_argument("--note", default="")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    evaluate(a.modes, a.note, a.verbose)
