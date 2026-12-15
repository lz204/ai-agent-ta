from app.rag.chunking import split_markdown
from app.rag.index import rrf_fuse, rrf_fuse_many, sparse_dot
from app.rag import query_rewrite
from eval.metrics import ndcg_at_k, recall_at_k, reciprocal_rank


def test_chunking_preserves_heading_path_and_code_block():
    md = """# Python
## 装饰器
正文一。

```python
def f(x):
    return x + 1
```

## 闭包
正文二。
"""
    chunks = split_markdown(md, "demo", chunk_size=80, overlap=10)
    assert all(c.doc == "demo" for c in chunks)
    assert chunks[0].title_path == "Python > 装饰器"
    joined = "\n".join(c.text for c in chunks)
    assert "def f(x):" in joined and "return x + 1" in joined
    assert any(c.title_path == "Python > 闭包" for c in chunks)
    # code block not split across chunks
    for c in chunks:
        assert c.text.count("```") % 2 == 0 or "```python" in c.text and "return x + 1" in c.text


def test_chunk_ids_deterministic():
    md = "# A\n## B\nhello\n"
    a = split_markdown(md, "doc")
    b = split_markdown(md, "doc")
    assert [c.id for c in a] == [c.id for c in b]
    assert a[0].id.startswith("doc#")


def test_rrf_fuse_prefers_docs_in_both_lists():
    fused = rrf_fuse(["a", "b", "c"], ["b", "a"], k=60, top_n=2)
    assert fused[0][0] in {"a", "b"}
    assert len(fused) == 2


def test_sparse_dot():
    assert sparse_dot({"1": 2.0, "2": 1.0}, {"1": 3.0, "3": 4.0}) == 6.0


def test_rrf_fuse_many_merges_any_number_of_rank_lists():
    fused = rrf_fuse_many([["a", "b"], ["b", "c"], ["b", "a"]], k=60, top_n=3)
    assert [i for i, _ in fused] == ["b", "a", "c"]
    assert fused[0][1] > fused[1][1]
    assert rrf_fuse(["a", "b"], ["b", "a"], k=60, top_n=2) == rrf_fuse_many([["a", "b"], ["b", "a"]], k=60, top_n=2)


def test_query_rewrite_dedupe_and_cap():
    out = query_rewrite._dedupe([" X ", "y", "y", "z", "w"], "x")
    assert out == ["x", "y", "z", "w"]


def test_expand_queries_fails_open_without_llm(monkeypatch):
    import app.llm as llm_mod

    def boom(*a, **k):
        raise RuntimeError("no api key")

    monkeypatch.setattr(llm_mod, "invoke_json", boom)
    assert query_rewrite.expand_queries("闭包是什么？") == ["闭包是什么？"]


def test_expand_queries_keeps_original_and_normalizes_variants(monkeypatch):
    import app.llm as llm_mod

    monkeypatch.setattr(
        llm_mod, "invoke_json",
        lambda *a, **k: {"queries": ["闭包 定义", "Closure", "闭包 定义", "x" * 201]},
    )
    assert query_rewrite.expand_queries("闭包是什么？") == ["闭包是什么？", "闭包 定义", "Closure"]


def test_metrics():
    retrieved = ["x", "a", "b", "c"]
    gold = ["a", "b"]
    assert recall_at_k(retrieved, gold, 5) == 1.0
    assert recall_at_k(retrieved, gold, 1) == 0.0
    assert reciprocal_rank(retrieved, gold) == 0.5
    assert 0 < ndcg_at_k(retrieved, gold, 5) <= 1.0
