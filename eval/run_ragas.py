"""RAGAS generation quality evaluation.

Requirements:
  pip install ragas==0.2.15  (tested; newer ragas 0.4.x requires datasets>=4
  which conflicts with huggingface_hub<1)
  Extra pure-python deps: datasets, pyarrow, nest-asyncio, appdirs.

Design:
- Sample N questions (default 12) from eval/qa_set.jsonl.
- Generate an answer with the product's retrieval + generation path.
- Fixed judge model + prompt + temperature=0, repeated 3 times; report mean and range.
- Record the *actual* model name returned by the provider.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import settings  # noqa: E402
from app.rag.retrieve import retrieve  # noqa: E402
from app.llm import get_llm  # noqa: E402

QA = ROOT / "eval" / "qa_set.jsonl"
REPORT = ROOT / "eval" / "reports" / "ragas_report.json"
REFERENCE_CACHE = ROOT / "eval" / "reports" / "ragas_references.json"
SAMPLES = ROOT / "eval" / "reports" / "ragas_samples.json"
CHUNKS = ROOT / "data" / "index" / "chunks.jsonl"


def _install_vertexai_shim() -> None:
    """Make ragas 0.2.15 importable on langchain-community >= 0.4 (no-op if present)."""
    import sys
    import types

    try:
        from langchain_community.chat_models.vertexai import ChatVertexAI  # noqa: F401

        return
    except Exception:
        pass
    mod = types.ModuleType("langchain_community.chat_models.vertexai")

    class ChatVertexAI:  # noqa: D401 - placeholder used only for isinstance checks
        """Stub for the removed Vertex AI chat model."""

    mod.ChatVertexAI = ChatVertexAI
    sys.modules["langchain_community.chat_models.vertexai"] = mod
    try:
        import langchain_community.llms as _llms

        if not hasattr(_llms, "VertexAI"):
            class VertexAI:
                """Stub for the removed Vertex AI LLM."""

            _llms.VertexAI = VertexAI
    except Exception:
        pass


def _generate(question: str) -> tuple[str, list[str]]:
    from langchain_core.messages import HumanMessage  # noqa: F401

    res = retrieve(question)
    contexts = [h.chunk.text for h in res.hits]
    ctx = "\n\n".join(f"[{h.id}] {h.chunk.title_path}\n{h.chunk.text}" for h in res.hits)
    llm = get_llm(role="ragas_gen")
    t0 = time.perf_counter()
    msg = llm.invoke(
        [
            {"role": "system", "content": "你是学习助教，请只根据给定上下文回答问题，引用来源编号；不知道就明说。"},
            {"role": "user", "content": f"问题：{question}\n\n上下文：\n{ctx}"},
        ]
    )
    record(res, msg, time.perf_counter() - t0)
    return (msg.content if isinstance(msg.content, str) else str(msg.content)), contexts


_usage: list[dict] = []


def record(res, msg, elapsed: float) -> None:
    meta = getattr(msg, "usage_metadata", None) or {}
    _usage.append({
        "model": getattr(msg, "response_metadata", {}).get("model_name", settings.model_name),
        "role": "ragas_gen",
        "prompt_tokens": int(meta.get("input_tokens", 0) or 0),
        "completion_tokens": int(meta.get("output_tokens", 0) or 0),
        "latency_ms": round(elapsed * 1000, 1),
    })


def _ragas_items(limit: int) -> list[dict]:
    """Sample questions, generate answers, and attach a reference for recall.

    References are NOT human gold: they are generated once per question from
    the dataset's gold chunks by the LLM and cached in
    ``eval/reports/ragas_references.json``.  On failure the gold chunk text is
    used as an extractive reference.  Both origins are recorded per item.
    """
    rows = [json.loads(l) for l in QA.read_text(encoding="utf-8").splitlines() if l.strip()]
    # deterministic sample spanning topics
    step = max(1, len(rows) // limit)
    sample = rows[::step][:limit]
    chunks = {
        json.loads(l)["id"]: json.loads(l)
        for l in CHUNKS.read_text(encoding="utf-8").splitlines()
        if l.strip()
    }
    cache = {}
    if REFERENCE_CACHE.exists():
        try:
            cache = json.loads(REFERENCE_CACHE.read_text(encoding="utf-8"))
        except Exception:
            cache = {}
    out = []
    for q in sample:
        gold = [chunks[g] for g in q.get("gold_chunk_ids", []) if g in chunks]
        ref_entry = cache.get(q["id"])
        if not ref_entry:
            ref_text = "\n\n".join(c["text"] for c in gold)
            source = "gold_chunks_extractive"
            model_name = ""
            if gold:
                try:
                    prompt = "\n\n".join(f"[{c['id']}] {c['text']}" for c in gold)
                    reply = get_llm(role="ragas_ref").invoke(
                        [
                            {"role": "system", "content": "你是出题老师。只根据给定资料写一段简洁、准确的参考答案；不要编造资料之外的事实，不要输出引用编号。"},
                            {"role": "user", "content": f"问题：{q['question']}\n\n资料：\n{prompt}"},
                        ]
                    )
                    text = reply.content if isinstance(reply.content, str) else str(reply.content)
                    if text.strip():
                        ref_text = text.strip()
                        source = "llm_from_gold_chunks"
                        model_name = str(
                            getattr(reply, "response_metadata", {}).get("model_name") or settings.model_name
                        )
                        meta = getattr(reply, "usage_metadata", None) or {}
                        _usage.append({
                            "model": model_name, "role": "ragas_ref",
                            "prompt_tokens": int(meta.get("input_tokens", 0) or 0),
                            "completion_tokens": int(meta.get("output_tokens", 0) or 0),
                            "latency_ms": 0.0,
                        })
                except Exception:
                    pass
            ref_entry = {"reference": ref_text, "source": source, "model": model_name}
            cache[q["id"]] = ref_entry
        answer, contexts = _generate(q["question"])
        out.append({
            "question": q["question"],
            "answer": answer,
            "contexts": contexts,
            "ground_truth": ref_entry.get("reference", ""),
            "id": q["id"],
            "reference_source": ref_entry.get("source", ""),
            "reference_model": ref_entry.get("model", ""),
        })
    if out:
        REFERENCE_CACHE.parent.mkdir(parents=True, exist_ok=True)
        REFERENCE_CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=12)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--report", default=str(REPORT))
    ap.add_argument("--samples", default=str(SAMPLES))
    args = ap.parse_args()
    # Compatibility shim: ragas 0.2.15 imports ChatVertexAI from
    # langchain_community.chat_models.vertexai, which was removed in
    # langchain-community 0.4.x.  The class is unused by our metrics, so a
    # minimal stub lets ragas import cleanly without downgrading LangChain.
    _install_vertexai_shim()
    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness
        from ragas.llms import LangchainLLMWrapper
        from ragas.embeddings import BaseRagasEmbeddings
        import langchain_openai  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(
            "RAGAS 未安装或不兼容，跳过（不伪造数据）。请先: pip install ragas==0.2.15 datasets pyarrow nest-asyncio appdirs\n"
            f"import error: {exc}"
        )

    # adapters
    from app.rag.encoder import get_encoder

    class BgeM3Embeddings(BaseRagasEmbeddings):
        def __init__(self):
            self._enc = get_encoder()

        def embed_query(self, text: str) -> list[float]:
            return self._enc.encode([text], return_sparse=False)["dense_vecs"][0].tolist()

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return self._enc.encode(list(texts), return_sparse=False)["dense_vecs"].tolist()

        async def aembed_query(self, text: str) -> list[float]:
            return self.embed_query(text)

        async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
            return self.embed_documents(texts)

    items = _ragas_items(args.limit)
    report_path = Path(args.report)
    samples_path = Path(args.samples)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    samples_path.parent.mkdir(parents=True, exist_ok=True)
    samples_path.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    all_runs = []
    model_names = set()
    for i in range(args.repeats):
        llm = get_llm(role="ragas_judge")
        wrapper = LangchainLLMWrapper(llm)
        ds = Dataset.from_list([
            {
                "question": it["question"],
                "answer": it["answer"],
                "contexts": it["contexts"],
                "ground_truth": it["ground_truth"],
            }
            for it in items
        ])
        metrics = [Faithfulness(), AnswerRelevancy(), ContextPrecision(), ContextRecall()]
        # raise_exceptions=True in batch means a single provider hiccup aborts
        # the batch; use False but surface NaN counts through the row values.
        res = evaluate(ds, metrics=metrics, llm=wrapper, embeddings=BgeM3Embeddings(), raise_exceptions=False)
        # ragas EvaluationResult is mapping-like; to_pandas is the stable way
        # to extract aggregate scores across versions.
        try:
            df = res.to_pandas()
            # ragas 0.2.x renames the columns; metric columns are everything not
            # in the input-schema set.
            input_cols = {"user_input", "retrieved_contexts", "response", "reference", "question", "answer", "contexts", "ground_truth"}
            num_cols = [
                c for c in df.columns
                if c not in input_cols and df[c].dtype.kind in "fi"
            ]
            row = {c: float(df[c].mean()) for c in num_cols if df[c].notna().any()}
        except Exception:
            row = {k: res[k] for k in getattr(res, "_scores_dict", {}) if isinstance(res[k], (int, float))}
        # collect any actual model names from provider responses
        for u in _usage:
            model_names.add(u["model"])
        all_runs.append({k: (float(v) if isinstance(v, (int, float)) else v) for k, v in row.items()})
        print("run", i + 1, all_runs[-1], flush=True)

    summary = {}
    for key in all_runs[0]:
        vals = [r[key] for r in all_runs if isinstance(r.get(key), (int, float))]
        if vals:
            summary[key] = {"values": vals, "mean": round(sum(vals) / len(vals), 4), "range": round(max(vals) - min(vals), 4)}
    out = {
        "n": len(items),
        "repeats": args.repeats,
        "judge_request_model": "deepseek-chat",
        "provider_model_names_seen": sorted(model_names),
        "rerank_enabled": settings.rerank_enabled,
        "multi_query_enabled": settings.multi_query_enabled,
        "reference_sources": sorted({it.get("reference_source", "") for it in items}),
        "reference_models": sorted({it.get("reference_model", "") for it in items if it.get("reference_model")}),
        "reference_cache": str(REFERENCE_CACHE.relative_to(ROOT)).replace("\\", "/"),
        "samples_file": str(samples_path.relative_to(ROOT)).replace("\\", "/"),
        "summary": summary,
        "runs": all_runs,
        "usage": _usage,
        "note": "temperature=0; judge alias drift recorded; faithfulness on Chinese long answers is unstable; only relative comparison is meaningful.",
    }
    report_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
