"""Compare the retrieval modes with pandas: which questions and documents fail, and which mode wins where.

Run:  python -m evals.analyze
Reads results.csv and evals/per_question.csv (both written by evals/eval_retrieval.py) and writes
docs/retrieval_comparison.md. It computes nothing new about retrieval; it only slices what was measured.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

from study.config import RESULTS_FILE
from study.retrieval import MODES

HERE = Path(__file__).parent
PER_QUESTION = HERE / "per_question.csv"
OUT_FILE = HERE.parent / "docs" / "retrieval_comparison.md"
NOISE_NOTE = ("45 questions is a small set: a difference of 1-2 questions is within noise, and slices of "
              "3-10 questions (one document, one question type) are noisier still.")

QUESTION_WORDS = {"what", "how", "why"}
YES_NO = {"is", "are", "was", "were", "does", "do", "did", "can", "could", "should", "will", "would"}
IMPERATIVE = {"explain", "describe", "compare", "define", "list", "name", "give", "state", "contrast", "summarize"}


def variant(embed_model):
    """'fine-tuned' rows carry '+ft' in embed_model (see evals/eval_finetuned.py); everything else is the base model."""
    return "fine-tuned" if "+ft" in str(embed_model) else "base"


def question_type(question):
    words = re.findall(r"[a-z']+", question.lower())
    first = words[0] if words else ""
    if first in QUESTION_WORDS:
        return first
    if first in {"which", "when", "where", "who"}:
        return "which/when/where/who"
    if first in YES_NO:
        return "yes/no"
    return "explain/describe" if first in IMPERATIVE else "other"


def latest_results(results):
    """Newest retrieval row for each (mode, variant)."""
    rows = results[(results["eval"] == "retrieval") & results["mode"].isin(MODES)].copy()
    rows["variant"] = rows["embed_model"].map(variant)
    rows = rows.drop_duplicates(["variant", "mode"], keep="last")
    rows["mode"] = pd.Categorical(rows["mode"], MODES, ordered=True)
    cols = ["variant", "mode", "recall@1", "recall@3", "recall@5", "mrr", "p50_ms", "p95_ms", "note", "timestamp"]
    return rows.sort_values(["variant", "mode"])[cols].reset_index(drop=True)


def load_per_question(path=PER_QUESTION):
    """Per-question rows from the newest run of each (mode, variant), with the slicing columns added."""
    df = pd.read_csv(path, dtype={"gold_pages": str, "got_pages": str, "embed_model": str, "note": str})
    key = df["timestamp"] + "|" + df["note"].fillna("") + "|" + df["embed_model"].fillna("") + "|" + df["mode"]
    df["run_id"] = (key != key.shift()).cumsum()
    df["variant"] = df["embed_model"].map(variant)
    df = df[df["run_id"] == df.groupby(["variant", "mode"])["run_id"].transform("max")].copy()
    df["doc_short"] = df["doc"].str.replace(r"^CN_|\.pdf$", "", regex=True)
    df["qtype"] = df["question"].map(question_type)
    df["gold_span"] = np.where(df["gold_pages"].str.contains(r"\|"), "2+ gold pages", "1 gold page")
    return df.reset_index(drop=True)


def ordered(frame):
    return frame[[m for m in MODES if m in frame.columns]]


def miss_table(latest):
    """Questions that some mode misses in its top 5. Cell = rank of the first correct page (0 = not found)."""
    ranks = ordered(latest.pivot(index="id", columns="mode", values="first_hit_rank"))
    info = latest.drop_duplicates("id").set_index("id")[["doc_short", "gold_pages", "question"]]
    info["question"] = info["question"].str.slice(0, 58)
    out = info.join(ranks)[lambda t: (ranks == 0).any(axis=1).reindex(t.index, fill_value=False)]
    return out.reset_index()


def hardest_questions(latest, top=8):
    """Questions with the lowest reciprocal rank averaged over the modes."""
    per_q = latest.groupby("id").agg(question=("question", "first"), doc=("doc_short", "first"),
                                     mean_rr=("rr", "mean"), missed_top5_by=("r5", lambda s: int((s == 0).sum())),
                                     not_first_in=("r1", lambda s: int((s == 0).sum())))
    per_q["question"] = per_q["question"].str.slice(0, 58)
    return per_q.sort_values(["mean_rr", "missed_top5_by"]).head(top).round(2).reset_index()


def rate_by(latest, by, value):
    """Mean of r1 / r5 / rr for each slice and mode, plus how many questions are in the slice."""
    table = ordered(latest.pivot_table(index=by, columns="mode", values=value, aggfunc="mean", observed=True))
    table.insert(0, "n", latest.groupby(by)["id"].nunique())
    return table.round(2)


def winners(latest, by):
    """For each slice, the mode with the highest MRR. Exact ties are shown as ties, not hidden."""
    mrr = ordered(latest.pivot_table(index=by, columns="mode", values="rr", aggfunc="mean", observed=True))
    best = mrr.max(axis=1)
    label = mrr.apply(lambda row: " = ".join(m for m in mrr.columns if np.isclose(row[m], best[row.name])), axis=1)
    out = pd.DataFrame({"n": latest.groupby(by)["id"].nunique(), "best_mode(s)": label, "best_MRR": best.round(2)})
    return out


def paired_change(per_question):
    """Base vs fine-tuned on the same questions: how many ranked better, worse, or the same."""
    rows = []
    for mode in MODES:
        a = per_question[(per_question["variant"] == "base") & (per_question["mode"] == mode)].set_index("id")
        b = per_question[(per_question["variant"] == "fine-tuned") & (per_question["mode"] == mode)].set_index("id")
        shared = a.index.intersection(b.index)
        if shared.empty:
            continue
        delta = (b.loc[shared, "rr"] - a.loc[shared, "rr"]).round(6)
        rows.append({"mode": mode, "questions": len(shared), "better": int((delta > 0).sum()),
                     "worse": int((delta < 0).sum()), "same": int((delta == 0).sum()),
                     "mean_rr_change": round(float(delta.mean()), 3)})
    return pd.DataFrame(rows)


def to_markdown(frame):
    """Small markdown table writer (avoids the extra 'tabulate' dependency)."""
    frame = frame.reset_index() if frame.index.name or isinstance(frame.index, pd.MultiIndex) else frame
    fmt = lambda v: f"{v:.2f}" if isinstance(v, float) else str(v)
    lines = ["| " + " | ".join(map(str, frame.columns)) + " |", "|" + "---|" * len(frame.columns)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join(lines)


def build_report(results, per_question):
    base = per_question[per_question["variant"] == "base"]
    sections = [("Latest result for each mode (from results.csv)", latest_results(results)),
                ("Questions some mode misses in its top 5 (cell = rank of first correct page, 0 = not found)",
                 miss_table(base)),
                ("Hardest questions (lowest MRR averaged over the modes)", hardest_questions(base)),
                ("Recall@1 by document", rate_by(base, "doc_short", "r1")),
                ("Recall@5 by document", rate_by(base, "doc_short", "r5")),
                ("Recall@1 by question type", rate_by(base, "qtype", "r1")),
                ("Recall@1 by number of gold pages", rate_by(base, "gold_span", "r1")),
                ("Best mode (by MRR) per document", winners(base, "doc_short")),
                ("Best mode (by MRR) per question type", winners(base, "qtype"))]
    change = paired_change(per_question)
    if not change.empty:
        sections.append(("Fine-tuned vs base embeddings, question by question", change))
    return sections


def main(results_path=RESULTS_FILE, per_question_path=PER_QUESTION, out_file=OUT_FILE):
    sections = build_report(pd.read_csv(results_path), load_per_question(per_question_path))
    md = ["# Retrieval comparison", "",
          "Generated by `python -m evals.analyze` from `results.csv` and `evals/per_question.csv`. " + NOISE_NOTE, ""]
    for title, table in sections:
        print(f"\n== {title}\n{table.to_string()}")
        md += [f"## {title}", "", to_markdown(table), ""]
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text("\n".join(md), encoding="utf-8")
    print(f"\nSaved {out_file}")


if __name__ == "__main__":
    main()
