"""Retrieval ablation: A (old chunking) -> B (new chunking, dense) -> C (+sparse RRF) -> D (+rerank).

Usage: python -m eval.run_retrieval
Outputs eval/reports/retrieval_report.md and retrieval_report.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import settings
from app.rag.encoder import BGEM3Encoder
from app.rag.index import rrf_fuse, sparse_dot
from app.rag.retrieve import retrieve, get_index
from eval.baseline import baseline_chunks_for_doc
from eval.metrics import evaluate_rows, quantiles

QA_PATH = ROOT / "eval" / "qa_set.jsonl"
REPORT_DIR = ROOT / "eval" / "reports"


def load_qa() -> list[dict]:
    return [json.loads(l) for l in QA_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]


def _baseline_corpus() -> list[dict]:
    chunks = []
    for f in sorted(settings.knowledge_dir.glob("**/*.md")):
        for c in baseline_chunks_for_doc(f.read_text(encoding="utf-8"), f.stem):
            chunks.append({"id": c.id, "doc": c.doc, "text": c.text, "seq": c.seq})
    return chunks


def _map_gold_to_baseline(baseline: list[dict], new_chunks: list[dict], gold_ids: list[str]) -> list[str]:
    """Map new-chunk gold ids to baseline chunk ids by character overlap with the gold chunk text."""
    new_by_id = {c["id"]: c for c in new_chunks}
    gold_texts = [new_by_id[g]["text"] for g in gold_ids if g in new_by_id]
    if not gold_texts:
        return []
    out = []
    for b in baseline:
        btext = b["text"].replace("\n", "")
        for g in gold_texts:
            gt = g.replace("\n", "")
            # require a contiguous 30-char overlap or high coverage of the shorter text
            if _shares_substring(btext, gt, 30) or (len(gt) > 0 and _coverage(btext, gt) > 0.5):
                out.append(b["id"])
                break
    return out


def _shares_substring(a: str, b: str, n: int) -> bool:
    if len(a) < n or len(b) < n:
        return bool(set(a[:n]) & set(b[:n])) and len(set(a) & set(b)) >= max(5, n // 3)
    grams = {a[i : i + n] for i in range(0, len(a) - n + 1)}
    return any(b[i : i + n] in grams for i in range(0, len(b) - n + 1))


def _coverage(a: str, b: str) -> float:
    sb = set(b)
    if not sb:
        return 0.0
    return len(set(a) & sb) / len(sb)


def main() -> None:
    import os

    import torch

    torch.set_num_threads(os.cpu_count() or 8)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    qa = load_qa()
    new_chunks = [
        json.loads(l)
        for l in (settings.index_dir / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    enc = BGEM3Encoder(batch_size=8)
    t0 = time.perf_counter()
    base = _baseline_corpus()
    base_vecs = enc.encode([c["text"] for c in base], return_sparse=False)["dense_vecs"]
    q_enc = enc.encode([q["question"] for q in qa], return_sparse=True)
    q_dense = q_enc["dense_vecs"]
    q_sparse = q_enc["lexical_weights"]
    print(f"encoded baseline={len(base)} chunks, queries={len(qa)} in {time.perf_counter()-t0:.1f}s")

    results: dict = {}
    rows_a, rows_b, rows_c, rows_d = [], [], [], []
    dense_lat, sparse_lat, rerank_lat = [], [], []
    import numpy as np

    for i, q in enumerate(qa):
        # A: old chunking + dense
        sims = base_vecs @ q_dense[i]
        order = np.argsort(-sims)[:10]
        a_ret = [base[j]["id"] for j in order]
        gold_a = _map_gold_to_baseline(base, new_chunks, q["gold_chunk_ids"])
        rows_a.append({"gold": gold_a, "retrieved": a_ret})

        # B/C/D use the real hybrid index
        idx = get_index()
        td = time.perf_counter()
        dh = idx.search_dense(q_dense[i], top_k=20)
        dense_lat.append((time.perf_counter() - td) * 1000)
        ts = time.perf_counter()
        sh = idx.search_sparse(q_sparse[i], top_k=20)
        sparse_lat.append((time.perf_counter() - ts) * 1000)
        b_ret = [x for x, _ in dh]
        fused = rrf_fuse([x for x, _ in dh], [x for x, _ in sh], k=60, top_n=20)
        c_ret = [x for x, _ in fused]
        rows_b.append({"gold": q["gold_chunk_ids"], "retrieved": b_ret})
        rows_c.append({"gold": q["gold_chunk_ids"], "retrieved": c_ret})

        # D: rerank top 20 -> top 5
        if i == 0:
            from app.rag.reranker import get_reranker

            rr = get_reranker()
        tr = time.perf_counter()
        top_texts = [idx.by_id[x].text for x, _ in fused]
        scores = rr.score(q["question"], top_texts)
        rerank_lat.append((time.perf_counter() - tr) * 1000)
        # Keep top 10 for metric comparability (Recall@10 / nDCG@10); the app
        # itself only injects the top 5 into the prompt.
        d_sorted = [x for x, _ in sorted(zip([x for x, _ in fused], scores), key=lambda kv: -kv[1])][:10]
        rows_d.append({"gold": q["gold_chunk_ids"], "retrieved": d_sorted})

    results["A_old_chunk_dense"] = evaluate_rows(rows_a)
    results["B_new_chunk_dense"] = evaluate_rows(rows_b)
    results["C_hybrid_rrf"] = evaluate_rows(rows_c)
    results["D_hybrid_rerank"] = evaluate_rows(rows_d)
    results["latency_ms"] = {
        "dense_score": quantiles(dense_lat),
        "sparse_score": quantiles(sparse_lat),
        "rerank_top20": quantiles(rerank_lat),
    }
    results["corpus"] = {"new_chunks": len(new_chunks), "baseline_chunks": len(base), "qa": len(qa)}
    results["models"] = {"embedding": "BAAI/bge-m3", "reranker": "BAAI/bge-reranker-v2-m3", "device": "cpu"}

    (REPORT_DIR / "retrieval_report.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# 检索消融报告", ""]
    lines.append(f"- 语料：new chunks {len(new_chunks)}；baseline chunks {len(base)}；QA {len(qa)}")
    lines.append("- embedding: BAAI/bge-m3 (CPU)；reranker: BAAI/bge-reranker-v2-m3 (CPU)")
    lines.append("- A 使用旧切分（150/10, 按 \\n）+ BGE-M3 dense（控制变量）；B 新切分 + dense；C + sparse RRF；D + rerank")
    lines.append("")
    lines.append("| 组 | 配置 | Recall@5 | Recall@10 | MRR | nDCG@10 | hit@5 | hit@10 |")
    lines.append("|---|---|---|---|---|---|---|---|")
    labels = {
        "A_old_chunk_dense": "A 旧切分+dense",
        "B_new_chunk_dense": "B 新切分+dense",
        "C_hybrid_rrf": "C 新切分+RRF",
        "D_hybrid_rerank": "D RRF+rerank",
    }
    for k in ["A_old_chunk_dense", "B_new_chunk_dense", "C_hybrid_rrf", "D_hybrid_rerank"]:
        m = results[k]
        lines.append(
            f"| {k.split('_')[0]} | {labels[k]} | {m['recall@5']:.4f} | {m['recall@10']:.4f} | {m['mrr']:.4f} | {m['ndcg@10']:.4f} | {m['hit@5']:.4f} | {m['hit@10']:.4f} |"
        )
    lines.append("")
    lines.append("## 延迟（ms，仅打分，不含 query embedding / LLM）")
    lines.append("")
    lines.append("| 阶段 | mean | p50 | p95 | max | n |")
    lines.append("|---|---|---|---|---|---|")
    for k, v in results["latency_ms"].items():
        lines.append(f"| {k} | {v.get('mean')} | {v.get('p50')} | {v.get('p95')} | {v.get('max')} | {v.get('n')} |")
    lines.append("")
    lines.append("注：A 组 gold id 由新切分 gold 按文本重叠映射到旧 chunk，映射规则见 eval/run_retrieval.py；映射失败题 gold 为空，会在 A 组计 0。")
    (REPORT_DIR / "retrieval_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
