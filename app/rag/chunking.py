"""Markdown chunking with heading paths and protected fenced code blocks.

Design:
- Split on Markdown headings into sections; a chunk never spans a heading.
- Each section carries ``title_path`` (e.g. ``Python基础 > 装饰器 > 闭包``).
- Code fences inside a section are atomic: if a section is too large we split on
  paragraph boundaries but never split inside a fenced block, and the fence is
  kept intact with surrounding text.
- Chunk size is measured in characters (default 512) with overlap 64; IDs are
  deterministic from doc slug + heading path + sequence number.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
FENCE_RE = re.compile(r"^\s*```")
DEFAULT_CHUNK_SIZE = 512
DEFAULT_OVERLAP = 64


@dataclass
class Chunk:
    id: str
    doc: str
    title_path: str
    seq: int
    text: str
    char_len: int = 0

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "doc": self.doc,
            "title_path": self.title_path,
            "seq": self.seq,
            "text": self.text,
        }


@dataclass
class _Section:
    title: str
    path: str
    text: str = ""
    code_blocks: list[str] = field(default_factory=list)


def slugify(name: str) -> str:
    base = re.sub(r"[^\w\u4e00-\u9fff-]+", "-", name, flags=re.UNICODE).strip("-").lower()
    return base or "doc"


def split_markdown(text: str, doc: str, chunk_size: int = DEFAULT_CHUNK_SIZE, overlap: int = DEFAULT_OVERLAP) -> list[Chunk]:
    """Split one Markdown document into chunks (heading-aware, code-safe)."""
    sections = _parse_sections(text)
    chunks: list[Chunk] = []
    slug = slugify(doc)
    seq = 0
    for sec in sections:
        if not sec.text.strip():
            continue
        parts = _split_section(sec.text.strip(), chunk_size, overlap)
        for part in parts:
            seq += 1
            chunks.append(
                Chunk(
                    id=f"{slug}#{seq:04d}",
                    doc=doc,
                    title_path=sec.path,
                    seq=seq,
                    text=part,
                    char_len=len(part),
                )
            )
    if not chunks:
        raise ValueError(f"document {doc!r} produced zero chunks")
    return chunks


def chunk_file(path, chunk_size: int = DEFAULT_CHUNK_SIZE, overlap: int = DEFAULT_OVERLAP) -> list[Chunk]:
    from pathlib import Path

    p = Path(path)
    return split_markdown(p.read_text(encoding="utf-8"), doc=p.stem, chunk_size=chunk_size, overlap=overlap)


def _parse_sections(text: str) -> list[_Section]:
    lines = text.splitlines()
    sections: list[_Section] = []
    stack: list[tuple[int, str]] = []
    current = _Section(title="(intro)", path="(intro)")
    buf: list[str] = []
    in_fence = False

    def flush() -> None:
        nonlocal current, buf
        current.text = "\n".join(buf).strip("\n")
        if current.text.strip():
            sections.append(current)

    for line in lines:
        if FENCE_RE.match(line):
            in_fence = not in_fence
            buf.append(line)
            continue
        m = None if in_fence else HEADING_RE.match(line)
        if m:
            flush()
            level = len(m.group(1))
            title = m.group(2).strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            path = " > ".join(t for _, t in stack)
            current = _Section(title=title, path=path)
            buf = []
        else:
            buf.append(line)
    flush()
    return sections


def _split_section(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split a section into paragraphs, never cutting a fenced code block."""
    blocks: list[str] = []
    lines = text.splitlines()
    buf: list[str] = []
    in_fence = False
    for line in lines:
        if FENCE_RE.match(line):
            in_fence = not in_fence
            buf.append(line)
            continue
        if not in_fence and line.strip() == "":
            if buf:
                blocks.append("\n".join(buf))
                buf = []
            continue
        buf.append(line)
    if buf:
        blocks.append("\n".join(buf))

    if not blocks:
        return []
    if sum(len(b) for b in blocks) <= chunk_size:
        return ["\n\n".join(blocks)]

    out: list[str] = []
    cur: list[str] = []
    cur_len = 0

    def emit() -> None:
        nonlocal cur, cur_len
        if cur:
            out.append("\n\n".join(cur))
            cur = []
            cur_len = 0

    for block in blocks:
        if len(block) > chunk_size:
            # A single code block longer than chunk_size: keep it whole; it is a
            # deliberate exception to preserve syntax.
            emit()
            out.append(block)
            continue
        if cur_len + len(block) + 2 > chunk_size and cur:
            prev = cur[-1] if cur else ""
            emit()
            if overlap and prev and len(prev) <= overlap:
                cur = [prev]
                cur_len = len(prev)
        cur.append(block)
        cur_len += len(block) + 2
    emit()

    # Add overlap only between adjacent plain text chunks (not before/after code-only snapshots).
    if overlap and len(out) > 1:
        merged: list[str] = []
        for i, part in enumerate(out):
            if i and not part.lstrip().startswith("```"):
                tail = out[i - 1][-overlap:]
                if tail and not tail.lstrip().startswith("```"):
                    part = tail + "\n" + part
            merged.append(part)
        out = merged
    return out


def chunk_id_for(doc: str, seq: int) -> str:
    return f"{slugify(doc)}#{seq:04d}"


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
