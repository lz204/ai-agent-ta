from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from app.config import settings
from app.rag.chunking import Chunk, chunk_file, content_hash


def load_knowledge_chunks(rebuild: bool = False) -> list[Chunk]:
    """Load chunks from Markdown files; deterministic and cached in chunks.jsonl."""
    settings.ensure_dirs()
    files = sorted(settings.knowledge_dir.glob("**/*.md"))
    if not files:
        return []
    chunks: list[Chunk] = []
    for f in files:
        chunks.extend(chunk_file(f))
    # stable ordering
    chunks.sort(key=lambda c: (c.doc, c.seq))
    record = {
        "files": {str(f.relative_to(settings.knowledge_dir)): content_hash(f.read_text(encoding="utf-8")) for f in files},
        "count": len(chunks),
    }
    meta_path = settings.index_dir / "chunks.meta.json"
    old = None
    if meta_path.exists():
        try:
            old = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            old = None
    if not rebuild and old == record and settings.chunks_path.exists():
        return [Chunk(**row) for row in _read_jsonl(settings.chunks_path)]
    with settings.chunks_path.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")
    meta_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return chunks


def load_cached_chunks() -> list[Chunk]:
    if not settings.chunks_path.exists():
        return []
    return [Chunk(**row) for row in _read_jsonl(settings.chunks_path)]


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _save_sparse(path: Path, chunks: list[Chunk]) -> None:
    payload = [{"id": c.id, "sparse": {} } for c in chunks]
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def build_dense_matrix(chunks: list[Chunk], vectors: np.ndarray) -> None:
    arr = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    arr = arr / norms
    np.save(settings.dense_path, arr)


def load_dense_matrix() -> np.ndarray | None:
    if not settings.dense_path.exists():
        return None
    return np.load(settings.dense_path)


def save_sparse_weights(rows: list[dict]) -> None:
    settings.index_dir.mkdir(parents=True, exist_ok=True)
    (settings.index_dir / "sparse.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8"
    )


def load_sparse_weights() -> list[dict]:
    p = settings.index_dir / "sparse.jsonl"
    if not p.exists():
        return []
    return _read_jsonl(p)


def check_freshness() -> dict:
    """Return a small health dict for /health."""
    out = {
        "chunks": 0,
        "has_dense": settings.dense_path.exists(),
        "has_sparse": (settings.index_dir / "sparse.jsonl").exists(),
        "knowledge_files": len(list(settings.knowledge_dir.glob("**/*.md"))),
    }
    if settings.chunks_path.exists():
        out["chunks"] = sum(1 for _ in settings.chunks_path.open(encoding="utf-8"))
    return out
