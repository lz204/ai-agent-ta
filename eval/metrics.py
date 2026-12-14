"""Retrieval metrics: Recall@K, MRR, nDCG@K (binary relevance)."""
from __future__ import annotations

import math


def recall_at_k(retrieved: list[str], gold: list[str], k: int) -> float:
    if not gold:
        return 0.0
    top = set(retrieved[:k])
    return len(top & set(gold)) / len(set(gold))


def reciprocal_rank(retrieved: list[str], gold: list[str]) -> float:
    g = set(gold)
    for i, doc in enumerate(retrieved, 1):
        if doc in g:
            return 1.0 / i
    return 0.0


def ndcg_at_k(retrieved: list[str], gold: list[str], k: int) -> float:
    g = set(gold)
    if not g:
        return 0.0
    dcg = 0.0
    for i, doc in enumerate(retrieved[:k], 1):
        if doc in g:
            dcg += 1.0 / math.log2(i + 1)
    ideal_hits = min(k, len(g))
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_rows(rows: list[dict], k_values: tuple[int, ...] = (5, 10)) -> dict:
    """rows: [{'gold': [...], 'retrieved': [...]}]"""
    n = len(rows)
    out: dict = {"n": n}
    for k in k_values:
        out[f"recall@{k}"] = round(sum(recall_at_k(r["retrieved"], r["gold"], k) for r in rows) / n, 4) if n else 0.0
        out[f"ndcg@{k}"] = round(sum(ndcg_at_k(r["retrieved"], r["gold"], k) for r in rows) / n, 4) if n else 0.0
    out["mrr"] = round(sum(reciprocal_rank(r["retrieved"], r["gold"]) for r in rows) / n, 4) if n else 0.0
    out["hit@5"] = round(sum(1 for r in rows if set(r["retrieved"][:5]) & set(r["gold"])) / n, 4) if n else 0.0
    out["hit@10"] = round(sum(1 for r in rows if set(r["retrieved"][:10]) & set(r["gold"])) / n, 4) if n else 0.0
    return out


def quantiles(values: list[float]) -> dict:
    if not values:
        return {}
    s = sorted(values)
    n = len(s)

    def q(p: float) -> float:
        idx = min(n - 1, max(0, int(round(p * (n - 1)))))
        return s[idx]

    return {
        "mean": round(sum(s) / n, 2),
        "p50": round(q(0.5), 2),
        "p95": round(q(0.95), 2),
        "max": round(s[-1], 2),
        "n": n,
    }
