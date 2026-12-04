"""Evaluate the WHOLE "Ask a question" feature (search + AI answer). Needs GROQ_API_KEY.

Per question:
  answer_rate      answerable questions that got an answer (not a needless refusal)
  correct_refusal  unanswerable questions correctly refused ("not in your notes")
  faithfulness     a second AI call (the judge) checks every claim against the cited passages
  hallucination    1 - faithfulness
  page_accuracy    at least one cited page is a correct (labelled) page
  malformed_rate   replies that broke the JSON format (even after one retry)
  latency, cost    p50/p95 end-to-end ms and USD per 1,000 questions

Run:  python -m evals.eval_answers --limit 10          (quick and cheap first try)
      python -m evals.eval_answers --mode hybrid_rerank --note "baseline"
"""
import argparse
import time

from pydantic import BaseModel, Field

from evals.benchmark import load_docs, load_golden, log_results, make_retriever, mean, p95
from study import features, llm
from study.config import JUDGE_MODEL, LLM_MODEL
from study.retrieval import MODES

JUDGE_SYSTEM = """You are a strict fact-checker. Decide whether EVERY factual claim in the ANSWER is
directly supported by the PASSAGES. Ignore citation markers like [1]. Reply with JSON only:
{"faithful": true, "unsupported_claims": []}"""


class Verdict(BaseModel):
    faithful: bool
    unsupported_claims: list[str] = Field(default_factory=list)


def judge(answer, passages, client=None):
    """LLM-as-a-judge. Not perfect: hand-check ~10 verdicts and report how often you agree."""
    text = "\n\n".join(f"[{i}] {p['text']}" for i, p in enumerate(passages, start=1))
    verdict, stats = llm.call_json(JUDGE_SYSTEM, f"PASSAGES:\n{text}\n\nANSWER:\n{answer}", Verdict,
                                   temperature=0, model=JUDGE_MODEL, client=client)
    return verdict, stats


def evaluate(mode, limit=None, note="", client=None, retriever=None, docs=None):
    docs = docs or load_docs()
    retriever = retriever or make_retriever(docs, use_vectors=(mode != "bm25"))
    cases = load_golden()[: limit or None]
    s = {k: [] for k in ("answered", "refused_ok", "faithful", "page_ok", "malformed", "ms", "cost", "judge_cost")}
    for case in cases:
        d = docs[case["doc"]]
        t = time.perf_counter()
        out = features.answer_question(case["question"], d["doc_id"], d["chunks"], retriever, mode=mode, client=client)
        s["ms"].append((time.perf_counter() - t) * 1000)
        s["cost"].append(out["usage"]["cost_usd"])
        s["malformed"].append(out["malformed"])
        refused = out["answer"] == features.NOT_FOUND
        if not case["gold_pages"]:
            s["refused_ok"].append(refused)
            line = "OK  refused" if refused else "BAD answered an unanswerable question"
        elif refused:
            s["answered"].append(False)
            line = "--  refused (answer was on pages %s)" % case["gold_pages"]
        else:
            s["answered"].append(True)
            verdict, js = judge(out["answer"], out["cited_chunks"], client=client)
            ok = bool(verdict and verdict.faithful)
            s["faithful"].append(ok)
            s["judge_cost"].append(js.cost_usd)
            s["page_ok"].append(any(p in case["gold_pages"] for p in out["pages"]))
            line = ("OK  faithful" if ok else f"BAD unsupported: {(verdict.unsupported_claims[:1] if verdict else ['judge failed'])}") \
                + f"  pages {out['pages']} (gold {case['gold_pages']})"
        print(f"{case['id']:4} {line[:95]:95} {s['ms'][-1]:7.0f} ms")

    row = {"eval": "answers", "note": note, "mode": mode, "llm": LLM_MODEL, "n": len(cases),
           "answer_rate": mean(s["answered"]), "correct_refusal": mean(s["refused_ok"]),
           "faithfulness": mean(s["faithful"]), "hallucination_rate": 1 - mean(s["faithful"]) if s["faithful"] else 0.0,
           "page_accuracy": mean(s["page_ok"]), "malformed_rate": mean(s["malformed"]),
           "p50_ms": sorted(s["ms"])[len(s["ms"]) // 2], "p95_ms": p95(s["ms"]),
           "usd_per_1k": mean(s["cost"]) * 1000}
    log_results(row)
    print()
    for k in ("answer_rate", "correct_refusal", "faithfulness", "hallucination_rate", "page_accuracy", "malformed_rate"):
        print(f"  {k:18} {row[k]:.1%}")
    print(f"  {'p50 / p95 ms':18} {row['p50_ms']:.0f} / {row['p95_ms']:.0f}")
    print(f"  {'USD per 1k':18} ${row['usd_per_1k']:.2f}   (judge, not counted: ${mean(s['judge_cost']) * 1000:.2f}/1k)")
    return row


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="hybrid_rerank", choices=MODES)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    evaluate(a.mode, a.limit, a.note)
