from app.rag.chunking import split_markdown
from app.rag.index import rrf_fuse, sparse_dot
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


def test_metrics():
    retrieved = ["x", "a", "b", "c"]
    gold = ["a", "b"]
    assert recall_at_k(retrieved, gold, 5) == 1.0
    assert recall_at_k(retrieved, gold, 1) == 0.0
    assert reciprocal_rank(retrieved, gold) == 0.5
    assert 0 < ndcg_at_k(retrieved, gold, 5) <= 1.0
