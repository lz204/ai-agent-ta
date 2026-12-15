"""Hybrid index: dense cosine + BGE-M3 sparse dot product + RRF + optional rerank.

All computation is exact (no ANN): corpus is ~100 chunks, so a full numpy scan
is both simpler and more accurate than an approximate index.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.config import settings
from app.rag.chunking import Chunk
from app.rag.corpus import (
    build_dense_matrix,
    load_cached_chunks,
    load_dense_matrix,
    load_knowledge_chunks,
    load_sparse_weights,
    save_sparse_weights,
)


@dataclass
class Hit:
    id: str
    score: float
    chunk: Chunk
    dense_score: float | None = None
    sparse_score: float | None = None
    rerank_score: float | None = None


def rrf_fuse_many(ranked_lists: list[list[str]], k: int = 60, top_n: int = 20) -> list[tuple[str, float]]:
    """Reciprocal-rank fusion over any number of ranked id lists."""
    scores: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, doc_id in enumerate(ranked):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top_n]


def rrf_fuse(dense: list[str], sparse: list[str], k: int = 60, top_n: int = 20) -> list[tuple[str, float]]:
    return rrf_fuse_many([dense, sparse], k=k, top_n=top_n)

def sparse_dot(q: dict[str, float], d: dict[str, float]) -> float:
    if len(q) > len(d):
        q, d = d, q
    return float(sum(w * d.get(t, 0.0) for t, w in q.items()))


class HybridIndex:
    def __init__(self, chunks: list[Chunk], dense: np.ndarray, sparse: list[dict[str, float]]):
        if len(chunks) != len(dense) or len(chunks) != len(sparse):
            raise ValueError("chunks/dense/sparse length mismatch")
        self.chunks = chunks
        self.by_id = {c.id: c for c in chunks}
        self.dense = dense.astype(np.float32)
        self.sparse = sparse

    @classmethod
    def load(cls) -> "HybridIndex":
        chunks = load_cached_chunks()
        if not chunks:
            chunks = load_knowledge_chunks(rebuild=True)
        dense = load_dense_matrix()
        if dense is None:
            raise FileNotFoundError("dense.npy missing; run `python -m app.build_index`")
        sparse = [r["sparse"] for r in load_sparse_weights()]
        if len(sparse) != len(chunks):
            raise ValueError("sparse index missing or stale; run `python -m app.build_index`")
        return cls(chunks, dense, sparse)

    def search_dense(self, q_vec: np.ndarray, top_k: int = 20) -> list[tuple[str, float]]:
        sims = self.dense @ q_vec.astype(np.float32)
        order = np.argsort(-sims)[:top_k]
        return [(self.chunks[i].id, float(sims[i])) for i in order]

    def search_sparse(self, q_sparse: dict[str, float], top_k: int = 20) -> list[tuple[str, float]]:
        scores = np.array([sparse_dot(q_sparse, d) for d in self.sparse], dtype=np.float32)
        order = np.argsort(-scores)[:top_k]
        return [(self.chunks[i].id, float(scores[i])) for i in order]

    def hybrid(
        self,
        q_dense: np.ndarray,
        q_sparse: dict[str, float],
        top_k: int = 20,
        rrf_k: int = 60,
    ) -> list[Hit]:
        dense_hits = self.search_dense(q_dense, top_k=top_k)
        sparse_hits = self.search_sparse(q_sparse, top_k=top_k)
        dense_score = {i: s for i, s in dense_hits}
        sparse_score = {i: s for i, s in sparse_hits}
        fused = rrf_fuse([i for i, _ in dense_hits], [i for i, _ in sparse_hits], k=rrf_k, top_n=top_k)
        return [
            Hit(
                id=i,
                score=s,
                chunk=self.by_id[i],
                dense_score=dense_score.get(i),
                sparse_score=sparse_score.get(i),
            )
            for i, s in fused
        ]


def build_index(rebuild: bool = True, batch_size: int = 8) -> dict:
    from app.rag.encoder import get_encoder

    chunks = load_knowledge_chunks(rebuild=rebuild)
    if not chunks:
        raise RuntimeError(f"no markdown files under {settings.knowledge_dir}")
    enc = get_encoder()
    texts = [f"{c.title_path}\n{c.text}" for c in chunks]
    out = enc.encode_corpus(texts, batch_size=batch_size) if False else enc.encode(texts, batch_size=batch_size)
    dense = out["dense_vecs"]
    build_dense_matrix(chunks, dense)
    rows = [{"id": c.id, "sparse": s} for c, s in zip(chunks, out["lexical_weights"])]
    save_sparse_weights(rows)
    return {
        "chunks": len(chunks),
        "dense_dim": int(dense.shape[1]),
        "sparse_terms_avg": sum(len(s) for s in out["lexical_weights"]) / len(chunks),
        "index_dir": str(settings.index_dir),
    }


if __name__ == "__main__":
    print(json.dumps(build_index(), ensure_ascii=False, indent=2))
