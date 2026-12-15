"""Does fine-tuning the embedding model help? Base vs fine-tuned on the same 45 golden questions.

Leave-one-document-out: the questions about a document are answered by the model that was trained
WITHOUT that document (see train/finetune_embeddings.py), so no gold passage was ever seen in
training. Questions, metrics and scoring code are the same as evals/eval_retrieval.py.

Run:  python -m train.finetune_embeddings --all-folds        (trains the 3 models, a few minutes each)
      python -m evals.eval_finetuned --note "finetuned embeddings"
"""
import argparse

import pandas as pd

from evals.analyze import paired_change
from evals.benchmark import load_docs, load_golden, log_per_question, log_results, make_retriever
from evals.eval_retrieval import score_cases, summarize
from study.config import EMBED_MODEL
from train.finetune_embeddings import fold_dir

MODES_TESTED = ["vector", "hybrid"]
FT_NAME = f"{EMBED_MODEL}+ft(lodo)"


def warm_up(retriever, doc, modes):
    """The first search of a mode builds caches; do it once, off the clock, so both models are timed alike."""
    for mode in modes:
        retriever.search("warm up", doc["doc_id"], doc["chunks"], mode=mode, k=5)


def evaluate(note="finetuned embeddings", modes=MODES_TESTED):
    docs, cases = load_docs(), load_golden(answerable_only=True)
    rows = {("base", m): [] for m in modes} | {("fine-tuned", m): [] for m in modes}
    for name, doc in docs.items():
        model_dir = fold_dir(name)
        if not model_dir.exists():
            raise SystemExit(f"{model_dir} not found. Run: python -m train.finetune_embeddings --all-folds")
        retrievers = {"base": make_retriever({name: doc}, embed_model=None, in_memory=True),
                      "fine-tuned": make_retriever({name: doc}, embed_model=str(model_dir), in_memory=True)}
        doc_cases = [c for c in cases if c["doc"] == name]
        for r in retrievers.values():
            warm_up(r, doc, modes)
        for mode in modes:                                 # alternate base / fine-tuned under the same conditions
            for variant, retriever in retrievers.items():
                rows[(variant, mode)] += score_cases(retriever, docs, doc_cases, mode)

    summary = []
    for mode in modes:
        for variant in ("base", "fine-tuned"):
            per_question = rows[(variant, mode)]
            embed = EMBED_MODEL if variant == "base" else FT_NAME
            row = summarize(per_question, f"{note}: {variant}", embed)
            summary.append({**row, "variant": variant})
            log_results(row)
            log_per_question(per_question, row["note"], embed)

    print(f"\n{'model':12}{'mode':9}{'R@1':>7}{'R@3':>7}{'R@5':>7}{'MRR':>7}{'p50 ms':>9}{'p95 ms':>9}")
    for r in summary:
        print(f"{r['variant']:12}{r['mode']:9}{r['recall@1']:7.0%}{r['recall@3']:7.0%}{r['recall@5']:7.0%}"
              f"{r['mrr']:7.2f}{r['p50_ms']:9.1f}{r['p95_ms']:9.1f}")

    long = pd.DataFrame([{"variant": v, "mode": m, **q} for (v, m), qs in rows.items() for q in qs])
    print(f"\nQuestion by question, fine-tuned vs base ({len(cases)} questions):")
    print(paired_change(long).to_string(index=False))
    long["doc"] = long["doc"].str.replace(r"^CN_|\.pdf$", "", regex=True)
    by_doc = long.groupby(["mode", "doc", "variant"])[["r1", "r5", "rr"]].mean().round(2).unstack("variant")
    print("\nBy document (r1 = Recall@1, r5 = Recall@5, rr = MRR):")
    print(by_doc.to_string())
    print(f"\nRows added to results.csv and evals/per_question.csv (embed_model '{FT_NAME}' = fine-tuned).")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--note", default="finetuned embeddings")
    a = ap.parse_args()
    evaluate(a.note)
