"""Training pairs for fine-tuning the embedding model: (synthetic question, benchmark chunk).

The questions are written by an LLM that only sees benchmark chunks (a few unrelated ones per
request). The golden-set questions are never shown to it and never used to build the data. The
only place they appear here is check_no_leakage(), whose job is to prove they are NOT in the
training pairs.
"""
import hashlib
import json
import random
import re
from pathlib import Path

from pydantic import BaseModel

from study.llm import call_json
from study.retrieval import tokenize

PAIRS_FILE = Path(__file__).resolve().parent.parent / "evals" / "train_pairs.jsonl"
MIN_CHUNK_CHARS = 150          # the short tail of a page makes poor training examples
QUESTIONS_PER_CHUNK = 3
NEAR_DUPLICATE = 0.8           # word-overlap (Jaccard) at which a question counts as a copy of a golden one

BATCH_SIZE = 4                 # chunks per LLM request: Groq's free tier allows only ~100 requests a day per model

SYSTEM = (
    "You write practice questions for students. You get several numbered passages from a networking textbook. "
    f"For EACH passage write {QUESTIONS_PER_CHUNK} different short questions that THAT passage answers "
    "(not the other passages). Vary them (what / how / why). Write them the way a student would ask, never "
    "mention 'the passage', 'the text' or 'the author', and do not copy a whole sentence. "
    'Reply with JSON only: {"passages": [{"passage": 1, "questions": ["...", "...", "..."]}, ...]}'
)

# Questions that point at "the book/text/author" are not how a student asks, and would teach the model to match filler words.
META_REFERENCE = re.compile(r"\b(the|this|these) (text|book|passage|author|authors|chapter|section|excerpt|"
                            r"explanation|reading|notes)\b|\baccording to\b", re.IGNORECASE)


# Models like to write non-breaking hyphens and curly quotes; the textbook text uses plain ones.
TYPOGRAPHY = str.maketrans({"‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-",
                            "‘": "'", "’": "'", "“": '"', "”": '"'})


class PassageQuestions(BaseModel):
    passage: int
    questions: list[str]


class BatchQuestions(BaseModel):
    passages: list[PassageQuestions]


def clean_questions(raw):
    """Keep well-formed, distinct questions that don't talk about 'the book'."""
    out, seen = [], set()
    for q in raw:
        q = " ".join(str(q).translate(TYPOGRAPHY).split())
        if 12 <= len(q) <= 250 and q.endswith("?") and q.lower() not in seen and not META_REFERENCE.search(q):
            seen.add(q.lower())
            out.append(q)
    return out[:QUESTIONS_PER_CHUNK]


def chunk_sha(text):
    """Short fingerprint, so a pair can be matched back to the exact chunk text it was written for."""
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def chunk_key(doc, page, idx):
    return f"{doc}|{page}|{idx}"


def pair_key(pair):
    return chunk_key(pair["doc"], pair["page"], pair["idx"])


def overlap(question, passage_words):
    """Share of the question's content words that also appear in the passage."""
    words = set(tokenize(question))
    return len(words & passage_words) / len(words) if words else 0.0


def generate_for_chunks(texts, model, client=None, temperature=0.7):
    """Ask the LLM for questions about several chunks in ONE request.

    Returns (questions_per_chunk, stats): a list aligned with `texts`, [] for a chunk that got nothing usable.
    A question that shares more words with another passage in the batch than with its own is dropped,
    as a guard against the model attaching a question to the wrong passage.
    """
    prompt = "\n\n".join(f"[Passage {i}]\n{t}" for i, t in enumerate(texts, start=1))
    obj, stats = call_json(SYSTEM, prompt, BatchQuestions, temperature=temperature, model=model, client=client,
                           max_tokens=1200, retries=1)
    found = {}
    for item in (obj.passages if obj else []):
        if 1 <= item.passage <= len(texts):
            found.setdefault(item.passage - 1, item.questions)
    words = [set(tokenize(t)) for t in texts]
    result = []
    for i in range(len(texts)):
        kept = []
        for q in clean_questions(found.get(i, [])):
            others = [overlap(q, w) for j, w in enumerate(words) if j != i]
            if not others or overlap(q, words[i]) >= max(others):
                kept.append(q)
        result.append(kept)
    return result, stats


def distant_batches(items, size=BATCH_SIZE):
    """Group items so each batch holds items far apart in the list (different pages and documents).
    Passages in one request then differ in topic, which makes mix-ups unlikely."""
    n_batches = -(-len(items) // size)
    return [items[k::n_batches] for k in range(n_batches)]


def normalize(question):
    return " ".join(re.findall(r"[a-z0-9]+", question.lower()))


def similarity(a, b):
    """Word overlap (Jaccard) between two questions, ignoring filler words like 'the' and 'how'."""
    ta, tb = set(tokenize(a)), set(tokenize(b))
    return len(ta & tb) / len(ta | tb) if ta and tb else 0.0


def check_no_leakage(pairs, golden_questions, threshold=NEAR_DUPLICATE):
    """Compare every training question with every golden question.

    Returns {"checked", "exact", "near", "max_similarity", "leaky"}: `leaky` lists the offending pairs.
    """
    golden = list(golden_questions)
    golden_norm = {normalize(g) for g in golden}
    leaky, exact, best = [], 0, 0.0
    for p in pairs:
        sims = [similarity(p["question"], g) for g in golden]
        top = max(sims, default=0.0)
        best = max(best, top)
        is_exact = normalize(p["question"]) in golden_norm
        exact += is_exact
        if is_exact or top >= threshold:
            leaky.append(p)
    return {"checked": len(pairs) * len(golden), "n_pairs": len(pairs), "n_golden": len(golden), "exact": exact,
            "near": len(leaky) - exact, "max_similarity": round(best, 3), "leaky": leaky}


def drop_leaky(pairs, golden_questions):
    """Remove any pair that copies a golden question. Returns (clean_pairs, report) and prints the check."""
    report = check_no_leakage(pairs, golden_questions)
    bad = {id(p) for p in report["leaky"]}
    clean = [p for p in pairs if id(p) not in bad]
    print(f"Leakage check: {report['n_pairs']} training questions vs {report['n_golden']} golden questions -> "
          f"{report['exact']} exact matches, {report['near']} near-duplicates (word overlap >= {NEAR_DUPLICATE}), "
          f"highest overlap {report['max_similarity']}. Removed {len(report['leaky'])}, kept {len(clean)}.")
    return clean, report


def pairs_without_doc(pairs, held_out_doc):
    """Leave-one-document-out: training data may not contain anything from the document being tested."""
    return [p for p in pairs if p["doc"] != held_out_doc]


def split_train_val(pairs, val_fraction=0.1, seed=42):
    """Split by CHUNK, not by pair: three questions about one chunk never land on both sides,
    or the validation loss would look better than it should."""
    keys = sorted({pair_key(p) for p in pairs})
    random.Random(seed).shuffle(keys)
    n_val = max(1, round(len(keys) * val_fraction)) if len(keys) > 1 else 0
    val_keys = set(keys[:n_val])
    return [p for p in pairs if pair_key(p) not in val_keys], [p for p in pairs if pair_key(p) in val_keys]


def chunk_texts(docs):
    """{chunk_key: text} for every benchmark chunk, from load_docs()."""
    return {chunk_key(name, c["page"], c["idx"]): c["text"] for name, d in docs.items() for c in d["chunks"]}


def load_pairs(path=PAIRS_FILE):
    path = Path(path)
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()] if path.exists() else []


def append_pairs(pairs, path=PAIRS_FILE):
    with open(path, "a", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
