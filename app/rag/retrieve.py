"""Retrieval service: query -> hybrid hits -> optional rerank."""
from __future__ import annotations

import time
from dataclasses import dataclass

from app.config import settings
from app.rag.index import Hit, HybridIndex


@dataclass
class RetrievalResult:
    hits: list[Hit]
    dense_rank: list[str]
    sparse_rank: list[str]
    timings_ms: dict[str, float]


_hybrid_index: HybridIndex | None = None


def get_index() -> HybridIndex:
    global _hybrid_index
    if _hybrid_index is None:
        _hybrid_index = HybridIndex.load()
    return _hybrid_index


def reset_index() -> None:
    global _hybrid_index
    _hybrid_index = None


def retrieve(
    query: str,
    top_k_retrieval: int | None = None,
    top_k_final: int | None = None,
    rerank: bool | None = None,
    dense_only: bool = False,
    sparse_only: bool = False,
    use_rerank: bool | None = None,
) -> RetrievalResult:
    from app.rag.encoder import get_encoder

    k = top_k_retrieval or settings.top_k_retrieval
    final_k = top_k_final or settings.top_k_final
    # Default comes from settings: rerank is opt-in (RERANK_ENABLED=1) because
    # the ablation showed no gain on the current eval set at a high CPU cost.
    if use_rerank is not None:
        rerank = use_rerank
    elif rerank is None:
        rerank = settings.rerank_enabled
    idx = get_index()
    t = {}
    t0 = time.perf_counter()
    enc = get_encoder()
    q = enc.encode([query])
    q_dense = q["dense_vecs"][0]
    q_sparse = q["lexical_weights"][0]
    t["embed_ms"] = (time.perf_counter() - t0) * 1000

    t1 = time.perf_counter()
    dense_hits = idx.search_dense(q_dense, top_k=k)
    t["dense_ms"] = (time.perf_counter() - t1) * 1000
    t1 = time.perf_counter()
    sparse_hits = idx.search_sparse(q_sparse, top_k=k)
    t["sparse_ms"] = (time.perf_counter() - t1) * 1000

    if dense_only:
        hits = [
            Hit(id=i, score=s, chunk=idx.by_id[i], dense_score=s)
            for i, s in dense_hits[:final_k]
        ]
        return RetrievalResult(hits, [i for i, _ in dense_hits], [i for i, _ in sparse_hits], t)
    if sparse_only:
        hits = [
            Hit(id=i, score=s, chunk=idx.by_id[i], sparse_score=s)
            for i, s in sparse_hits[:final_k]
        ]
        return RetrievalResult(hits, [i for i, _ in dense_hits], [i for i, _ in sparse_hits], t)

    hits = idx.hybrid(q_dense, q_sparse, top_k=k, rrf_k=settings.rrf_k)

    if rerank and hits:
        from app.rag.reranker import get_reranker

        t1 = time.perf_counter()
        rr = get_reranker()
        scores = rr.score(query, [h.chunk.text for h in hits])
        for h, s in zip(hits, scores):
            h.rerank_score = s
        hits.sort(key=lambda h: (-(h.rerank_score or 0.0), -h.score))
        t["rerank_ms"] = (time.perf_counter() - t1) * 1000
    else:
        t["rerank_ms"] = 0.0
    hits = hits[:final_k]
    return RetrievalResult(hits, [i for i, _ in dense_hits], [i for i, _ in sparse_hits], t)
