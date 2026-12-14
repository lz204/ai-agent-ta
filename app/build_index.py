"""Pipeline entry: build the chunk + dense + sparse index.

Usage: ``python -m app.build_index`` (from project root)
"""
from __future__ import annotations

import json
import time

from app.rag.index import build_index


def main() -> None:
    t0 = time.time()
    info = build_index(rebuild=True)
    info["seconds"] = round(time.time() - t0, 2)
    print(json.dumps(info, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
