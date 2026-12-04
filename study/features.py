"""The four study features, now grounded in the student's own document.

Every feature:
  1. picks the right chunks (search for a question/topic, or an even spread for "whole document"),
  2. numbers them [1]..[n] with their page,
  3. asks the LLM for a strict JSON shape (Pydantic),
  4. maps the model's source numbers back to REAL page numbers, and drops any it made up.
"""
from typing import Optional

from pydantic import BaseModel, Field, field_validator, model_validator

from study import llm
from study.config import COVERAGE_CHARS, TOP_K

NOT_FOUND = "I couldn't find this in your notes."


# ---------------- choosing context ----------------
def spread_chunks(chunks, budget=COVERAGE_CHARS):
    """Evenly spaced chunks across the WHOLE document, within a character budget.
    (The old app used only the first 9,000 characters, so later pages were never covered.)"""
    if not chunks:
        return []
    avg = max(1, sum(len(c["text"]) for c in chunks) // len(chunks))
    n = max(1, min(len(chunks), budget // avg))
    step = len(chunks) / n
    return [chunks[int(i * step)] for i in range(n)]


def context_for(chunks, retriever=None, doc_id=None, topic=None, k=8):
    if topic and retriever is not None:
        results, _ = retriever.search(topic, doc_id, chunks, k=k)
        return [c for c, _ in results]
    return spread_chunks(chunks)


def number_sources(chunks):
    return "\n\n".join(f"[{i}] (page {c['page']})\n{c['text']}" for i, c in enumerate(chunks, start=1))


def page_of(n, chunks):
    return chunks[n - 1]["page"] if isinstance(n, int) and 1 <= n <= len(chunks) else None


# ---------------- 1. Ask a question (RAG with citations) ----------------
class CitedAnswer(BaseModel):
    answer: str = Field(min_length=1)
    citations: list[int] = Field(default_factory=list)


ASK_SYSTEM = f"""You are a study tutor. Answer ONLY from the numbered sources from the student's notes.
- End every factual sentence with the source numbers that support it, like [1] or [2][3].
- If the sources don't contain the answer, set "answer" to "{NOT_FOUND}" and "citations" to [].
- No outside knowledge. Be clear and concise (2-6 sentences).
Reply with JSON only: {{"answer": "...", "citations": [1, 2]}}"""


def enforce_citations(parsed: Optional[CitedAnswer], n_sources: int) -> CitedAnswer:
    """Code-level guarantee: citations must point at real sources; no valid citation -> not found."""
    if parsed is None:
        return CitedAnswer(answer=NOT_FOUND, citations=[])
    valid = sorted({c for c in parsed.citations if 1 <= c <= n_sources})
    if parsed.answer.strip() == NOT_FOUND or not valid:
        return CitedAnswer(answer=NOT_FOUND, citations=[])
    return CitedAnswer(answer=parsed.answer, citations=valid)


def answer_question(question, doc_id, chunks, retriever, mode=None, client=None):
    results, info = retriever.search(question, doc_id, chunks, mode=mode, k=TOP_K)
    srcs = [c for c, _ in results]
    parsed, stats = llm.call_json(ASK_SYSTEM, f"Sources:\n{number_sources(srcs)}\n\nQuestion: {question}",
                                  CitedAnswer, temperature=0, client=client)
    final = enforce_citations(parsed, len(srcs))
    cited = [srcs[n - 1] for n in final.citations]
    return {
        "answer": final.answer,
        "sources": [{"n": n, "page": c["page"], "snippet": c["text"][:220]} for n, c in zip(final.citations, cited)],
        "pages": sorted({c["page"] for c in cited}),
        "cited_chunks": cited, "retrieved": srcs,
        "dropped_citations": sorted(set(parsed.citations) - set(final.citations)) if parsed else [],
        "malformed": parsed is None, "retrieval": info,
        "usage": {"input_tokens": stats.input_tokens, "output_tokens": stats.output_tokens,
                  "cost_usd": stats.cost_usd, "llm_ms": stats.latency_ms},
    }


# ---------------- 2. Summary ----------------
class KeyPoint(BaseModel):
    point: str
    sources: list[int] = Field(default_factory=list)


class KeyTerm(BaseModel):
    term: str
    definition: str


class Summary(BaseModel):
    overview: str
    key_points: list[KeyPoint] = Field(min_length=1, max_length=10)
    key_terms: list[KeyTerm] = Field(default_factory=list, max_length=12)


SUMMARY_SYSTEM = """You are an expert academic tutor. Summarize ONLY what the numbered sources say.
Reply with JSON only:
{"overview": "2-3 sentences", "key_points": [{"point": "...", "sources": [1]}],
 "key_terms": [{"term": "...", "definition": "simple definition"}]}
Give 5-8 key points covering the WHOLE material (beginning, middle and end), each with its source numbers."""


def generate_summary(doc_id, chunks, retriever=None, topic=None, client=None):
    ctx = context_for(chunks, retriever, doc_id, topic)
    data, stats = llm.call_json(SUMMARY_SYSTEM, number_sources(ctx), Summary, temperature=0.2, client=client)
    if data is None:
        raise RuntimeError("The AI returned an invalid summary twice. Please try again.")
    return {
        "overview": data.overview,
        "key_points": [{"text": kp.point, "pages": sorted({p for p in (page_of(s, ctx) for s in kp.sources) if p})}
                       for kp in data.key_points],
        "key_terms": [kt.model_dump() for kt in data.key_terms],
        "usage": stats.__dict__,
    }


# ---------------- 3. Flashcards ----------------
class Card(BaseModel):
    term: str = Field(min_length=1)
    definition: str = Field(min_length=1)
    source: Optional[int] = None


class CardSet(BaseModel):
    flashcards: list[Card] = Field(min_length=1, max_length=15)


CARDS_SYSTEM = """Create study flashcards ONLY from the numbered sources.
Reply with JSON only: {"flashcards": [{"term": "concept or question", "definition": "clear answer", "source": 1}]}
Make 8-12 cards spread across ALL the sources; "source" is the number the card came from."""


def generate_flashcards(doc_id, chunks, retriever=None, topic=None, client=None):
    ctx = context_for(chunks, retriever, doc_id, topic)
    data, stats = llm.call_json(CARDS_SYSTEM, number_sources(ctx), CardSet, temperature=0.3, client=client)
    if data is None:
        raise RuntimeError("The AI returned invalid flashcards twice. Please try again.")
    return [{"term": c.term, "definition": c.definition, "page": page_of(c.source, ctx)} for c in data.flashcards]


# ---------------- 4. Quiz ----------------
class QuizQ(BaseModel):
    question: str = Field(min_length=5)
    options: list[str] = Field(min_length=4, max_length=4)
    correct_index: int = Field(ge=0, le=3)
    explanation: str = ""
    source: Optional[int] = None

    @field_validator("options")
    @classmethod
    def options_unique(cls, v):
        if len({o.strip().lower() for o in v}) != 4:
            raise ValueError("options must be 4 different answers")
        return v


class Quiz(BaseModel):
    questions: list[QuizQ] = Field(min_length=1)

    @model_validator(mode="after")
    def not_too_many(self):
        self.questions = self.questions[:10]
        return self


GUIDANCE = {"easy": "basic definitions and recall", "medium": "applying concepts and some analysis",
            "hard": "deep analysis, comparisons and edge cases"}


def quiz_system(n, difficulty):
    return f"""Write {n} multiple-choice questions ONLY from the numbered sources.
Difficulty: {difficulty.upper()} - {GUIDANCE.get(difficulty, GUIDANCE['medium'])}.
Each question: exactly 4 different options, one correct answer that the source clearly supports,
a short explanation, and "source" = the source number it came from. Spread questions across the sources.
Reply with JSON only: {{"questions": [{{"question": "...", "options": ["A","B","C","D"],
"correct_index": 0, "explanation": "...", "source": 1}}]}}"""


def generate_quiz(doc_id, chunks, retriever=None, difficulty="medium", num_questions=5, topic=None, client=None):
    ctx = context_for(chunks, retriever, doc_id, topic)
    data, stats = llm.call_json(quiz_system(num_questions, difficulty), number_sources(ctx), Quiz,
                                temperature=0.4, client=client)
    if data is None:
        raise RuntimeError("The AI returned an invalid quiz twice. Please try again.")
    return [{**q.model_dump(exclude={"source"}), "page": page_of(q.source, ctx),
             "source_text": ctx[q.source - 1]["text"] if page_of(q.source, ctx) else ""}
            for q in data.questions[:num_questions]]
