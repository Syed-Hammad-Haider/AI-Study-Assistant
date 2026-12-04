"""Evaluate QUIZ quality: are the generated questions correct and grounded in the notes?
Needs GROQ_API_KEY.

For each benchmark document we generate a quiz, then a judge checks every question:
  grounded   the marked-correct option is supported by the source passage it cites
  unique     no other option is also correct (a real multiple-choice requirement)
  coverage   how many different pages the quiz draws from (old app: only the first ~4 pages)
  valid      passed the strict format check (4 different options, index 0-3, etc.)

Run:  python -m evals.eval_quiz --questions 8 --note "baseline"
"""
import argparse

from pydantic import BaseModel

from evals.benchmark import load_docs, log_results, mean
from study import features, llm
from study.config import JUDGE_MODEL

QUIZ_JUDGE = """You check a multiple-choice question against its SOURCE passage.
Answer two things: is the option marked correct actually supported by the SOURCE ("grounded"),
and is it the ONLY correct option ("unique")? Reply with JSON only: {"grounded": true, "unique": true, "reason": "..."}"""


class QuizVerdict(BaseModel):
    grounded: bool
    unique: bool
    reason: str = ""


def evaluate(n_questions=8, difficulty="medium", note="", client=None):
    docs = load_docs()
    grounded, unique, pages_covered, valid = [], [], [], []
    for name, d in docs.items():
        try:
            qs = features.generate_quiz(d["doc_id"], d["chunks"], difficulty=difficulty,
                                        num_questions=n_questions, client=client)
            valid.append(True)
        except RuntimeError:
            valid.append(False)
            print(f"{name}: invalid quiz output")
            continue
        total_pages = len({c["page"] for c in d["chunks"]})
        pages_covered.append(len({q["page"] for q in qs if q["page"]}) / max(1, min(total_pages, n_questions)))
        print(f"\n{name}  ({len(qs)} questions, pages {sorted({q['page'] for q in qs if q['page']})} of {total_pages})")
        for q in qs:
            if not q["source_text"]:
                grounded.append(False); unique.append(False)
                print(f"  BAD no valid source  {q['question'][:70]}")
                continue
            opts = "\n".join(f"{i}. {o}" for i, o in enumerate(q["options"]))
            v, _ = llm.call_json(QUIZ_JUDGE, f"SOURCE:\n{q['source_text']}\n\nQUESTION: {q['question']}\n{opts}\n"
                                 f"MARKED CORRECT: {q['correct_index']}", QuizVerdict, temperature=0,
                                 model=JUDGE_MODEL, client=client)
            g, u = bool(v and v.grounded), bool(v and v.unique)
            grounded.append(g); unique.append(u)
            print(f"  {'OK ' if g and u else 'BAD'} p.{q['page']}  {q['question'][:70]}" + ("" if g and u else f"  ({v.reason[:60] if v else 'judge failed'})"))
    row = {"eval": "quiz", "note": note, "difficulty": difficulty, "n": len(grounded),
           "quiz_valid_rate": mean(valid), "grounded_rate": mean(grounded), "unique_answer_rate": mean(unique),
           "page_coverage": mean(pages_covered)}
    log_results(row)
    print(f"\n  grounded {row['grounded_rate']:.0%} | unique answer {row['unique_answer_rate']:.0%} | "
          f"page coverage {row['page_coverage']:.0%} | valid output {row['quiz_valid_rate']:.0%}")
    return row


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", type=int, default=8)
    ap.add_argument("--difficulty", default="medium", choices=["easy", "medium", "hard"])
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    evaluate(a.questions, a.difficulty, a.note)
