"""Write synthetic training questions for every benchmark chunk, with the LLM.

Run:  python -m train.make_pairs                 (about 15 minutes on Groq's free tier)
      python -m train.make_pairs --limit 8       (try it on 8 chunks first)

Groq's free tier allows about 100 requests per model per day, so four chunks go into each request.
The script resumes where it stopped (chunks already in evals/train_pairs.jsonl are skipped), so if a
request fails, run it again and only the missing chunks are retried.
"""
import argparse
import os
import time
import types
from collections import deque

import openai
from dotenv import load_dotenv

from evals.benchmark import load_docs
from study import llm
from study.config import LLM_BASE_URL
from train.pairs import (BATCH_SIZE, MIN_CHUNK_CHARS, PAIRS_FILE, append_pairs, chunk_key, chunk_sha,
                         distant_batches, generate_for_chunks, load_pairs, pair_key)

GENERATOR_MODEL = "openai/gpt-oss-20b"   # writing short questions is easy; its daily quota is separate from the 120b model's
TOKENS_PER_MINUTE = 6500                 # Groq's free tier allows 8,000; stay below it
EXPECTED_OUTPUT_TOKENS = 700
MAX_PASSES = 3                           # chunks a request failed on are retried in the next pass


class LowEffortClient:
    """Wraps an OpenAI client. Writing questions needs little thinking, and a reasoning model
    left to itself spends several times more tokens on it, which the free tier counts."""

    def __init__(self, client, model):
        self._client, self._low = client, "gpt-oss" in model
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        if self._low:
            kwargs["reasoning_effort"] = "low"
        return self._client.chat.completions.create(**kwargs)


class Pacer:
    """Sleeps just long enough that the last 60 seconds of calls stay under the token budget."""

    def __init__(self, budget=TOKENS_PER_MINUTE, clock=time.monotonic, sleep=time.sleep):
        self.budget, self.clock, self.sleep, self.used = budget, clock, sleep, deque()

    def wait(self, expected):
        while True:
            now = self.clock()
            while self.used and now - self.used[0][0] > 60:
                self.used.popleft()
            if sum(t for _, t in self.used) + expected <= self.budget:
                return
            self.sleep(max(0.5, 60 - (now - self.used[0][0])))

    def record(self, tokens):
        self.used.append((self.clock(), tokens))


def main(limit=None, model=GENERATOR_MODEL):
    load_dotenv(".env")
    from openai import OpenAI
    client = LowEffortClient(OpenAI(api_key=os.environ["GROQ_API_KEY"], base_url=LLM_BASE_URL, max_retries=6), model)
    llm._client = client

    docs = load_docs()
    pacer, started = Pacer(), time.time()
    for attempt in range(1, MAX_PASSES + 1):
        done = {pair_key(p) for p in load_pairs()}
        todo = [(name, c) for name, d in docs.items() for c in d["chunks"]
                if len(c["text"]) >= MIN_CHUNK_CHARS and chunk_key(name, c["page"], c["idx"]) not in done]
        if limit:
            todo = todo[:limit]
        if not todo:
            break
        batches = distant_batches(todo, BATCH_SIZE)
        print(f"Pass {attempt}: {len(done)} chunks done; {len(todo)} to write in {len(batches)} requests with {model}")
        for n, batch in enumerate(batches, start=1):
            texts = [c["text"] for _, c in batch]
            pacer.wait(sum(len(t) for t in texts) // 3 + EXPECTED_OUTPUT_TOKENS)
            try:
                per_chunk, stats = generate_for_chunks(texts, model, client=client)
            except openai.RateLimitError:
                raise SystemExit("Groq's rate limit is exhausted (the free tier allows ~100 requests per model per day). "
                                 "Progress is saved; run the script again later and it continues.")
            except openai.BadRequestError as exc:     # Groq could not produce valid JSON for this batch; retried next pass
                print(f"  request {n}/{len(batches)} skipped: {str(exc)[:90]}")
                continue
            pacer.record(stats.input_tokens + stats.output_tokens)
            for (name, c), questions in zip(batch, per_chunk):
                if questions:
                    append_pairs([{"doc": name, "page": c["page"], "idx": c["idx"], "chunk_sha": chunk_sha(c["text"]),
                                   "question": q, "generator": model} for q in questions])
            print(f"  request {n}/{len(batches)} done, {time.time() - started:.0f}s, {len(load_pairs())} pairs so far")
        if limit:
            break
    left = sum(1 for name, d in docs.items() for c in d["chunks"] if len(c["text"]) >= MIN_CHUNK_CHARS
               and chunk_key(name, c["page"], c["idx"]) not in {pair_key(p) for p in load_pairs()})
    print(f"Done. {len(load_pairs())} pairs in {PAIRS_FILE.name}; {left} eligible chunks have no pairs"
          + (" (the model gave no usable question for them; that is fine)" if left else "") + ".")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    ap.add_argument("--model", default=GENERATOR_MODEL)
    a = ap.parse_args()
    main(a.limit, a.model)
