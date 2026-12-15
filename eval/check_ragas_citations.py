"""Deterministic citation check for RAGAS samples (no LLM).

Extracts chunk ids from each answer (both ``[id]`` and ``来源：id`` forms) and
checks that the id exists in the index and its text is present in that
sample's retrieved contexts.  This validates traceability, not answer quality.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "eval" / "reports" / "ragas_samples.json"
CHUNKS = ROOT / "data" / "index" / "chunks.jsonl"
CITE = re.compile(r"([a-z0-9][\w.\-]*#\d+)")


def main() -> None:
    chunks = {json.loads(l)["id"]: json.loads(l) for l in CHUNKS.read_text(encoding="utf-8").splitlines() if l.strip()}
    rows = json.loads(SAMPLES.read_text(encoding="utf-8"))
    bad = []
    total = 0
    bracket_samples = 0
    for r in rows:
        cites = sorted(set(CITE.findall(r["answer"])))
        total += len(cites)
        if any(f"[{c}]" in r["answer"] for c in cites):
            bracket_samples += 1
        for cid in cites:
            chunk = chunks.get(cid)
            if chunk is None:
                bad.append({"sample": r["id"], "cite": cid, "why": "missing_in_index"})
            elif not any(chunk["text"] in ctx for ctx in r["contexts"]):
                bad.append({"sample": r["id"], "cite": cid, "why": "not_in_retrieved_contexts"})
    out = {
        "samples": len(rows),
        "citations": total,
        "bad": bad,
        "samples_without_citation": [r["id"] for r in rows if not CITE.findall(r["answer"])],
        "bracket_samples": bracket_samples,
        "non_bracket_samples": len(rows) - bracket_samples,
    }
    (ROOT / "eval" / "reports" / "ragas_citation_check.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
