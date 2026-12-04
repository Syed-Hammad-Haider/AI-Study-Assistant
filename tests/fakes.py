"""Stand-ins for the real models so tests run in a second, offline, for free."""
import hashlib
import json
import types

from study.retrieval import Retriever, VectorStore, tokenize


class FakeEmbedder:
    """64 numbers from hashed words: crude 'meaning', good enough to test the plumbing."""
    dim = 64

    def _vec(self, text):
        v = [0.0] * self.dim
        for w in tokenize(text):
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1
        n = sum(x * x for x in v) ** 0.5 or 1.0
        return [x / n for x in v]

    def embed_docs(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


class FakeReranker:
    def rerank(self, query, candidates, n=5):
        q = set(tokenize(query))
        ranked = sorted(candidates, key=lambda c: len(q & set(tokenize(c[0]["text"]))), reverse=True)
        return [(c, 1.0) for c, _ in ranked[:n]]


def fake_retriever():
    from qdrant_client import QdrantClient
    store = VectorStore(FakeEmbedder(), client=QdrantClient(":memory:"))
    return Retriever(reranker=FakeReranker(), store=store)


def fake_llm(reply):
    """A client whose create() returns `reply` (a dict -> JSON, a str as-is, or a function of kwargs)."""
    def create(**kwargs):
        content = reply(kwargs) if callable(reply) else reply
        if isinstance(content, (dict, list)):
            content = json.dumps(content)
        msg = types.SimpleNamespace(content=content)
        usage = types.SimpleNamespace(prompt_tokens=1000, completion_tokens=150)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)], usage=usage)
    return types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create)))
