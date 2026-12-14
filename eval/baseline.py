"""Old-style baseline chunking: chunk_size 150, overlap 10, split only on '\\n'.

Used for ablation row A.  The original pipeline (bge-large-zh + Chroma k=1) is
recorded separately as A0; row A uses the *new* embedding (BGE-M3 dense) with
the old chunking so the chunking effect is isolated.
"""
from __future__ import annotations

from dataclasses import dataclass

CHUNK_SIZE = 150
OVERLAP = 10


@dataclass
class BaselineChunk:
    id: str
    doc: str
    seq: int
    text: str


def baseline_chunks_for_doc(text: str, doc: str) -> list[BaselineChunk]:
    lines = text.split("\n")
    chunks: list[str] = []
    cur = ""
    for line in lines:
        candidate = line if not cur else cur + "\n" + line
        if len(candidate) <= CHUNK_SIZE:
            cur = candidate
        else:
            if cur:
                chunks.append(cur)
            # hard split long lines at CHUNK_SIZE
            while len(line) > CHUNK_SIZE:
                chunks.append(line[:CHUNK_SIZE])
                line = line[CHUNK_SIZE - OVERLAP:]
            cur = line
    if cur:
        chunks.append(cur)
    # add overlap between adjacent chunks
    with_overlap = []
    for i, ch in enumerate(chunks):
        if i and OVERLAP > 0:
            ch = chunks[i - 1][-OVERLAP:] + ch
        with_overlap.append(ch)
    return [BaselineChunk(id=f"{doc}#b{i+1:04d}", doc=doc, seq=i + 1, text=t) for i, t in enumerate(with_overlap)]
