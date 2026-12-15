"""Held-out retrieval ablation: dense, hybrid RRF, +rerank, +multi-query.

Runs on ``eval/qa_heldout.jsonl`` (frozen).  The point is to check whether the
dev-set conclusions (especially rerank not helping) survive on paraphrased,
unseen questions, and to measure the query-rewrite contribution separately
from rerank:

    B = new chunks + dense
    C = B + sparse RRF (original query)
    D = C + rerank      (isolates rerank)
    E = C + multi-query (isolates query rewriting; no rerank)

Usage: python -m eval.run_heldout_ablation [--skip-rerank]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import settings
from app.rag.encoder import BGEM3Encoder
from app.rag.index import rrf_fuse, rrf_fuse_many
from app.rag.query_rewrite import expand_queries
from app.rag.retrieve import get_index
from eval.metrics import evaluate_rows, quantiles

QA_PATH = ROOT / "eval" / "qa_heldout.jsonl"
REPORT_DIR = ROOT / "eval" / "reports"
REWRITE_CACHE = REPORT_DIR / "heldout_rewrites.json"


def _load_qa() -> list[dict]:
    return [json.loads(l) for l in QA_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]


def _load_or_rewrite(qa: list[dict]) -> tuple[dict[str, list[str]], dict]:
    cache: dict[str, list[str]] = {}
    if REWRITE_CACHE.exists():
        try:
            cache = json.loads(REWRITE_CACHE.read_text(encoding="utf-8"))
        except Exception:
            cache = {}
    changed = False
    failures = 0
    for q in qa:
        if q["id"] in cache:
            continue
        variants = expand_queries(q["question"])
        cache[q["id"]] = variants
        changed = True
        if len(variants) <= 1:
            failures += 1
        print("rewrite", q["id"], variants, flush=True)
    if changed:
        REWRITE_CACHE.parent.mkdir(parents=True, exist_ok=True)
        REWRITE_CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
    extra = [len(v) - 1 for v in cache.values()]
    meta = {"questions": len(qa), "rewrite_fail_open": failures,
            "avg_variants": round(sum(extra) / max(1, len(extra)), 2) if extra else 0.0,
            "cache": str(REWRITE_CACHE.relative_to(ROOT)).replace("\\", "/")}
    return cache, meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-rerank", action="store_true")
    args = ap.parse_args()

    import torch

    torch.set_num_threads(os.cpu_count() or 8)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    qa = _load_qa()
    idx = get_index()
    enc = BGEM3Encoder(batch_size=8)
    rewrites, rewrite_meta = _load_or_rewrite(qa)

    t0 = time.perf_counter()
    q_enc = enc.encode([q["question"] for q in qa], return_dense=True, return_sparse=True)
    q_dense, q_sparse = q_enc["dense_vecs"], q_enc["lexical_weights"]
    # Encode all variants of all questions in one batched call.
    flat_variants: list[str] = []
    spans: dict[str, tuple[int, int]] = {}
    for q in qa:
        start = len(flat_variants)
        flat_variants.extend(rewrites.get(q["id"], [q["question"]]))
        spans[q["id"]] = (start, len(flat_variants))
    v_enc = enc.encode(flat_variants, return_dense=True, return_sparse=True) if flat_variants else None
    print(f"encoded {len(qa)} queries + {len(flat_variants)} variants in {time.perf_counter()-t0:.1f}s", flush=True)

    rows = {name: [] for name in ("B_dense", "C_hybrid_rrf", "D_hybrid_rerank", "E_hybrid_multi_query")}
    lat = {"embed": [], "dense": [], "sparse": [], "rerank": []}
    reranker = None
    for i, q in enumerate(qa):
        gold = q["gold_chunk_ids"]
        t = time.perf_counter()
        dense20 = idx.search_dense(q_dense[i], top_k=20)
        dense_s = (time.perf_counter() - t) * 1000
        t = time.perf_counter()
        sparse20 = idx.search_sparse(q_sparse[i], top_k=20)
        sparse_s = (time.perf_counter() - t) * 1000
        lat["dense"].append(dense_s)
        lat["sparse"].append(sparse_s)
        b_ret = [x for x, _ in dense20]
        fused = rrf_fuse([x for x, _ in dense20], [x for x, _ in sparse20], k=60, top_n=20)
        c_ret = [x for x, _ in fused]
        rows["B_dense"].append({"gold": gold, "retrieved": b_ret[:10]})
        rows["C_hybrid_rrf"].append({"gold": gold, "retrieved": c_ret[:10]})

        # D: rerank the original-query fused top20.
        if not args.skip_rerank:
            if reranker is None:
                from app.rag.reranker import get_reranker

                reranker = get_reranker()
            t = time.perf_counter()
            scores = reranker.score(q["question"], [idx.by_id[x].text for x, _ in fused])
            lat["rerank"].append((time.perf_counter() - t) * 1000)
            d_sorted = [x for x, _ in sorted(zip([x for x, _ in fused], scores), key=lambda kv: -kv[1])]
            rows["D_hybrid_rerank"].append({"gold": gold, "retrieved": d_sorted[:10]})
        else:
            rows["D_hybrid_rerank"].append({"gold": gold, "retrieved": []})

        # E: fuse dense/sparse lists from every query variant (original included).
        start, end = spans[q["id"]]
        all_dense = []
        all_sparse = []
        for j in range(start, end):
            all_dense.append([x for x, _ in idx.search_dense(v_enc["dense_vecs"][j], top_k=20)])
            all_sparse.append([x for x, _ in idx.search_sparse(v_enc["lexical_weights"][j], top_k=20)])
        e_fused = rrf_fuse_many(all_dense + all_sparse, k=60, top_n=20)
        rows["E_hybrid_multi_query"].append({"gold": gold, "retrieved": [x for x, _ in e_fused][:10]})

    results = {name: evaluate_rows(rs) for name, rs in rows.items()}
    results["latency_ms"] = {k: quantiles(v) for k, v in lat.items() if v}
    results["meta"] = {
        "qa_file": str(QA_PATH.relative_to(ROOT)).replace("\\", "/"),
        "qa_count": len(qa),
        "split": "heldout",
        "rerank_skipped": bool(args.skip_rerank),
        "rewrite": rewrite_meta,
        "warning": "Held-out set was authored after tuning from the same knowledge base; not an external human benchmark.",
    }
    (REPORT_DIR / "retrieval_heldout_report.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = ["# 独立 held-out 检索消融报告", ""]
    lines.append(f"- 数据集：`eval/qa_heldout.jsonl`（{len(qa)} 题，调参后新写、冻结；与 dev 同知识库/同作者，非外部人工集）")
    lines.append("- B=dense；C=B+sparse RRF（原始 query）；D=C+rerank（单独衡量 rerank）；E=C+多查询改写（单独衡量 query rewrite，不叠加 rerank）")
    lines.append(f"- 多查询改写：平均额外变体 {rewrite_meta['avg_variants']}，fail-open {rewrite_meta['rewrite_fail_open']} 题；缓存 `{rewrite_meta['cache']}`")
    lines.append("")
    lines.append("| 组 | 配置 | Recall@5 | Recall@10 | MRR | nDCG@10 | hit@5 | hit@10 |")
    lines.append("|---|---|---|---|---|---|---|---|")
    labels = {
        "B_dense": "B dense",
        "C_hybrid_rrf": "C dense+sparse RRF",
        "D_hybrid_rerank": "D C+rerank",
        "E_hybrid_multi_query": "E C+multi-query",
    }
    for name in ("B_dense", "C_hybrid_rrf", "D_hybrid_rerank", "E_hybrid_multi_query"):
        m = results[name]
        lines.append(
            f"| {name.split('_')[0]} | {labels[name]} | {m['recall@5']:.4f} | {m['recall@10']:.4f} | "
            f"{m['mrr']:.4f} | {m['ndcg@10']:.4f} | {m['hit@5']:.4f} | {m['hit@10']:.4f} |"
        )
    lines.append("")
    lines.append("## 延迟（ms，仅打分）")
    lines.append("")
    lines.append("| 阶段 | mean | p50 | p95 | max | n |")
    lines.append("|---|---|---|---|---|---|")
    for k, v in results["latency_ms"].items():
        lines.append(f"| {k} | {v.get('mean')} | {v.get('p50')} | {v.get('p95')} | {v.get('max')} | {v.get('n')} |")
    lines.append("")
    lines.append("注意：held-out 题由同一作者、基于同一知识库在调参后编写，仍可能受作者偏好影响；")
    lines.append("它不是外部标注集。若要对外声称泛化能力，需要独立标注者/真实用户问题。")
    (REPORT_DIR / "retrieval_heldout_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
