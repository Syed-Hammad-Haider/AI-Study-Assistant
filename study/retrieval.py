"""Find the chunks of ONE document that best answer a question.

Modes (compare them with evals/eval_retrieval.py):
  bm25           keyword search: same words ("TCP handshake" finds "three-way handshake ... TCP")
  vector         meaning search: same idea ("how does the receiver slow the sender" finds "flow control")
  hybrid         both lists merged with Reciprocal Rank Fusion (RRF)
  hybrid_rerank  hybrid, then a cross-encoder re-reads the top 20 and keeps the best 5

Each chunk is a dict: {"id": int, "doc_id": int, "page": int, "text": str}
"""
import logging
import re
import time

from study.config import (CANDIDATES, EMBED_MODEL, QDRANT_DIR, RERANK_MODEL, RRF_K, TOP_K, USE_VECTORS)

log = logging.getLogger(__name__)
MODES = ["bm25", "vector", "hybrid", "hybrid_rerank"]
STOP = set("a an the is are was were be been to of in on for and or with how do does did i my can what "
           "which who why when it its this that these those you your from by as at if use using about into".split())


def tokenize(text):
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP]


# ---------------- keyword search ----------------
class BM25Index:
    """BM25 ranks chunks that contain the question's RARE words, several times, in a short chunk."""

    def __init__(self, chunks):
        from rank_bm25 import BM25Okapi
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(c["text"]) or ["_"] for c in chunks])

    def search(self, query, n=CANDIDATES):
        scores = self.bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:n]
        return [(self.chunks[i], float(scores[i])) for i in order]


# ---------------- meaning search ----------------
class Embedder:
    """Text -> 384 numbers ("vector"). Similar meaning -> similar numbers."""
    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # what bge models expect

    def __init__(self, model=EMBED_MODEL):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model)
        self.dim = self.model.get_sentence_embedding_dimension()

    def embed_docs(self, texts):
        return self.model.encode(texts, normalize_embeddings=True, batch_size=32).tolist()

    def embed_query(self, text):
        return self.model.encode(self.QUERY_PREFIX + text, normalize_embeddings=True).tolist()


class VectorStore:
    """All chunk vectors live in one Qdrant collection; each point remembers its doc_id,
    so a search only looks inside the document the student is studying."""
    COLLECTION = "chunks"

    def __init__(self, embedder, client=None, path=QDRANT_DIR):
        from qdrant_client import QdrantClient
        self.embedder = embedder
        self.client = client or QdrantClient(path=str(path))
        self._ensure()

    def _ensure(self):
        from qdrant_client.models import Distance, VectorParams
        if not self.client.collection_exists(self.COLLECTION):
            self.client.create_collection(self.COLLECTION, vectors_config=VectorParams(
                size=self.embedder.dim, distance=Distance.COSINE))

    def add(self, chunks):
        from qdrant_client.models import PointStruct
        if not chunks:
            return
        vectors = self.embedder.embed_docs([c["text"] for c in chunks])
        self.client.upsert(self.COLLECTION, points=[
            PointStruct(id=c["id"], vector=v, payload={"doc_id": c["doc_id"], "page": c["page"]})
            for c, v in zip(chunks, vectors)])

    def delete_doc(self, doc_id):
        from qdrant_client.models import FieldCondition, Filter, FilterSelector, MatchValue
        self.client.delete(self.COLLECTION, points_selector=FilterSelector(filter=Filter(
            must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))])))

    def has_doc(self, doc_id):
        from qdrant_client.models import FieldCondition, Filter, MatchValue
        return self.client.count(self.COLLECTION, count_filter=Filter(must=[FieldCondition(
            key="doc_id", match=MatchValue(value=doc_id))]), exact=True).count > 0

    def search(self, query, doc_id, by_id, n=CANDIDATES):
        from qdrant_client.models import FieldCondition, Filter, MatchValue
        hits = self.client.query_points(self.COLLECTION, query=self.embedder.embed_query(query), limit=n,
                                        query_filter=Filter(must=[FieldCondition(
                                            key="doc_id", match=MatchValue(value=doc_id))])).points
        return [(by_id[h.id], float(h.score)) for h in hits if h.id in by_id]


# ---------------- merging + reranking ----------------
def rrf_fuse(result_lists, k=RRF_K, n=CANDIDATES):
    """Each list gives every chunk 1/(k + rank) points; points add up. Uses ranks only,
    so BM25 scores (like 14.2) and cosine scores (like 0.81) never need comparing."""
    votes, keep = {}, {}
    for results in result_lists:
        for rank, (chunk, _) in enumerate(results, start=1):
            votes[chunk["id"]] = votes.get(chunk["id"], 0.0) + 1.0 / (k + rank)
            keep[chunk["id"]] = chunk
    best = sorted(votes, key=votes.get, reverse=True)[:n]
    return [(keep[i], votes[i]) for i in best]


class Reranker:
    """Reads question + chunk TOGETHER and scores the match. Accurate but slow -> only ~20 candidates."""

    def __init__(self, model=RERANK_MODEL):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(model)

    def rerank(self, query, candidates, n=TOP_K):
        if not candidates:
            return []
        scores = self.model.predict([(query, c["text"]) for c, _ in candidates])
        order = sorted(range(len(candidates)), key=lambda i: scores[i], reverse=True)[:n]
        return [(candidates[i][0], float(scores[i])) for i in order]


class Retriever:
    """Runs any mode for one document. Models load lazily; if vectors are unavailable
    (USE_VECTORS=0 or sentence-transformers not installed) it falls back to bm25 and says so."""

    def __init__(self, embedder=None, reranker=None, store=None, use_vectors=USE_VECTORS):
        self._embedder, self._reranker, self._store = embedder, reranker, store
        self.use_vectors = use_vectors
        self._bm25_cache = {}
        self.vector_error = None
        self.reranker_error = None

    # -- lazy loaders --
    @property
    def store(self):
        if self._store is None and self.use_vectors and self.vector_error is None:
            try:
                self._store = VectorStore(self._embedder or Embedder())
            except Exception as e:  # missing package, no internet for first download, etc.
                self.vector_error = str(e)
                log.warning("Vector search disabled, using keyword search only: %s", e)
        return self._store

    @property
    def reranker(self):
        if self._reranker is None and self.use_vectors and self.reranker_error is None:
            try:
                self._reranker = Reranker()
            except Exception as e:
                self.reranker_error = str(e)
                log.warning("Reranker disabled: %s", e)
        return self._reranker

    def bm25(self, doc_id, chunks):
        key = (doc_id, len(chunks))
        if key not in self._bm25_cache:
            self._bm25_cache = {k: v for k, v in self._bm25_cache.items() if k[0] != doc_id}
            self._bm25_cache[key] = BM25Index(chunks)
        return self._bm25_cache[key]

    def index(self, chunks):
        """Call after upload: puts the new chunks into the vector store."""
        if self.store is not None:
            self.store.add(chunks)

    def forget(self, doc_id):
        self._bm25_cache = {k: v for k, v in self._bm25_cache.items() if k[0] != doc_id}
        if self.store is not None:
            self.store.delete_doc(doc_id)

    def search(self, query, doc_id, chunks, mode=None, k=TOP_K):
        """Returns (results, info). results = [(chunk, score)], info = {mode_used, ms}."""
        from study.config import DEFAULT_MODE
        mode = mode or DEFAULT_MODE
        start = time.perf_counter()
        if mode != "bm25" and self.store is None:
            mode = "bm25"
        by_id = {c["id"]: c for c in chunks}
        if mode == "bm25":
            results = self.bm25(doc_id, chunks).search(query)
        elif mode == "vector":
            results = self.store.search(query, doc_id, by_id)
        else:
            results = rrf_fuse([self.bm25(doc_id, chunks).search(query), self.store.search(query, doc_id, by_id)])
            if mode == "hybrid_rerank":
                if self.reranker is not None:
                    results = self.reranker.rerank(query, results, n=k)
                else:
                    mode = "hybrid"
        return results[:k], {"mode_used": mode, "ms": (time.perf_counter() - start) * 1000}
