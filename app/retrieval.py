"""Dense, keyword and hybrid retrieval with optional reranking."""
import numpy as np

MODES = ("dense", "bm25", "hybrid", "hybrid_rerank")
RRF_K = 60
CANDIDATES = 30


class Retriever:
    def __init__(self, store, reranker):
        self.store, self.reranker = store, reranker

    def search(self, query: str, k: int = 6, mode: str = "hybrid_rerank", doc_ids: list[int] | None = None):
        if mode not in MODES:
            raise ValueError(f"Unknown retrieval mode: {mode}")
        store = self.store
        with store.lock:
            chunks = store.chunks
            allowed = {i for i, c in enumerate(chunks) if not doc_ids or c["doc_id"] in doc_ids}
            if not allowed or not query.strip():
                return []
            dense: list[int] = []
            if mode != "bm25":
                # Exact search over everything, so a document filter never starves the results.
                _, ids = store.index.search(store.embedder.encode([query]), len(chunks))
                dense = [int(i) for i in ids[0] if int(i) in allowed][:CANDIDATES]
            sparse: list[int] = []
            if mode != "dense":
                sparse = [i for i, _ in store.bm25.search(query) if i in allowed][:CANDIDATES]

            fused: dict[int, float] = {}
            for ranking in (dense, sparse):
                for rank, i in enumerate(ranking, start=1):
                    fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + rank)
            order = sorted(fused, key=lambda i: (-fused[i], i))
            scores = fused

            if mode == "hybrid_rerank" and order:
                order = order[:CANDIDATES]
                raw = np.array(self.reranker.score(query, [chunks[i]["text"] for i in order]))
                if not self.reranker.neural:
                    # The lexical scorer is weak alone, so blend it with the fused rank.
                    prior = np.array([fused[i] for i in order])
                    raw = 0.6 * raw + 0.4 * prior / prior.max()
                scores = {i: float(s) for i, s in zip(order, raw)}
                order = sorted(order, key=lambda i: -scores[i])

            return [
                {
                    **chunks[i],
                    "score": round(float(scores[i]), 4),
                    "dense_rank": dense.index(i) + 1 if i in dense else None,
                    "bm25_rank": sparse.index(i) + 1 if i in sparse else None,
                }
                for i in order[:k]
            ]
