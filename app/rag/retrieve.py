"""Retrieval service: query -> hybrid hits -> optional rerank."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from app.config import settings
from app.rag.index import Hit, HybridIndex, rrf_fuse_many


@dataclass
class RetrievalResult:
    hits: list[Hit]
    dense_rank: list[str]
    sparse_rank: list[str]
    timings_ms: dict[str, float]
    queries: list[str] = field(default_factory=list)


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
    multi_query: bool | None = None,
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
    # Multi-query is off by default after the held-out ablation
    # (MULTI_QUERY_ENABLED=1 enables it); the rewriter fails open so retrieval
    # never breaks when the LLM is down.
    if multi_query is None:
        multi_query = settings.multi_query_enabled
    queries = [query]
    if multi_query:
        from app.rag.query_rewrite import expand_queries

        queries = expand_queries(query)
    idx = get_index()
    t = {}
    t0 = time.perf_counter()
    enc = get_encoder()
    encoded = enc.encode(queries)
    q_dense_list = encoded["dense_vecs"]
    q_sparse_list = encoded["lexical_weights"]
    t["embed_ms"] = (time.perf_counter() - t0) * 1000

    t1 = time.perf_counter()
    dense_lists = [idx.search_dense(v, top_k=k) for v in q_dense_list]
    t["dense_ms"] = (time.perf_counter() - t1) * 1000
    t1 = time.perf_counter()
    sparse_lists = [idx.search_sparse(w, top_k=k) for w in q_sparse_list]
    t["sparse_ms"] = (time.perf_counter() - t1) * 1000
    dense_hits = dense_lists[0]
    sparse_hits = sparse_lists[0]

    if dense_only:
        hits = [
            Hit(id=i, score=s, chunk=idx.by_id[i], dense_score=s)
            for i, s in dense_hits[:final_k]
        ]
        return RetrievalResult(hits, [i for i, _ in dense_hits], [i for i, _ in sparse_hits], t, queries)
    if sparse_only:
        hits = [
            Hit(id=i, score=s, chunk=idx.by_id[i], sparse_score=s)
            for i, s in sparse_hits[:final_k]
        ]
        return RetrievalResult(hits, [i for i, _ in dense_hits], [i for i, _ in sparse_hits], t, queries)

    # (dense, sparse) rank lists for every query variant -> one RRF pass.
    fused = rrf_fuse_many(
        [[i for i, _ in hits_] for hits_ in dense_lists]
        + [[i for i, _ in hits_] for hits_ in sparse_lists],
        k=settings.rrf_k,
        top_n=k,
    )
    # Report the best per-variant dense/sparse score for each fused hit.
    dense_score: dict[str, float] = {}
    for hits_ in dense_lists:
        for i, s in hits_:
            dense_score[i] = max(dense_score.get(i, float("-inf")), s)
    sparse_score: dict[str, float] = {}
    for hits_ in sparse_lists:
        for i, s in hits_:
            sparse_score[i] = max(sparse_score.get(i, float("-inf")), s)
    hits = [
        Hit(id=i, score=s, chunk=idx.by_id[i], dense_score=dense_score.get(i), sparse_score=sparse_score.get(i))
        for i, s in fused
    ]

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
    return RetrievalResult(hits, [i for i, _ in dense_hits], [i for i, _ in sparse_hits], t, queries)
