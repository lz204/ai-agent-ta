"""Parallel downloader for the two HF models via hf-mirror (resumable)."""
from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

MIRROR = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")
ROOT = Path(__file__).resolve().parent.parent / "models"


def get_size(url: str) -> int:
    with httpx.stream("GET", url, headers={"Range": "bytes=0-0"}, follow_redirects=True, timeout=60) as r:
        r.raise_for_status()
        cr = r.headers.get("content-range", "")
        if "/" in cr:
            return int(cr.rsplit("/", 1)[1])
        return int(r.headers["content-length"])


def download(url: str, dest: Path, chunk_size: int = 8 * 1024 * 1024, workers: int = 6) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        try:
            total = get_size(url)
            if dest.stat().st_size == total:
                print(f"skip {dest.name} ({total} bytes)", flush=True)
                return
        except Exception:
            pass
    total = get_size(url)
    ranges = [(s, min(s + chunk_size - 1, total - 1)) for s in range(0, total, chunk_size)]
    print(f"download {dest.name}: {total/1048576:.1f} MB in {len(ranges)} chunks", flush=True)
    t0 = time.time()
    got = 0

    def fetch(rng):
        s, e = rng
        for attempt in range(5):
            try:
                with httpx.stream("GET", url, headers={"Range": f"bytes={s}-{e}"}, follow_redirects=True, timeout=180) as r:
                    r.raise_for_status()
                    data = b"".join(r.iter_bytes())
                    if len(data) != e - s + 1:
                        raise IOError(f"short range {s}-{e}: {len(data)}")
                    return s, data
            except Exception as exc:
                if attempt == 4:
                    raise
                time.sleep(2 * (attempt + 1))
        raise RuntimeError("unreachable")

    tmp = dest.with_suffix(dest.suffix + ".part")
    with open(tmp, "wb") as f:
        f.truncate(total)
    with ThreadPoolExecutor(workers) as ex:
        with open(tmp, "r+b") as f:
            for s, data in ex.map(fetch, ranges):
                f.seek(s)
                f.write(data)
                got += len(data)
                if got % (64 * 1024 * 1024) < len(data):
                    elapsed = time.time() - t0
                    print(f"  {dest.name}: {got/1048576:.0f}/{total/1048576:.0f} MB {got/1048576/max(elapsed,1):.1f} MB/s", flush=True)
    tmp.replace(dest)
    print(f"done {dest.name} in {time.time()-t0:.0f}s", flush=True)


def fetch_file(repo: str, rfilename: str, local: Path) -> None:
    url = f"{MIRROR}/{repo}/resolve/main/{rfilename}"
    if rfilename.endswith((".bin", ".pt", ".safetensors")):
        download(url, local)
    else:
        local.parent.mkdir(parents=True, exist_ok=True)
        r = httpx.get(url, follow_redirects=True, timeout=60)
        r.raise_for_status()
        local.write_bytes(r.content)
        print("ok", local.name, len(r.content), flush=True)


def main() -> None:
    specs = [
        ("BAAI/bge-m3", ROOT / "bge-m3", [
            "config.json", "sentence_bert_config.json", "tokenizer.json", "tokenizer_config.json",
            "special_tokens_map.json", "sentencepiece.bpe.model", "1_Pooling/config.json",
            "modules.json", "pytorch_model.bin", "colbert_linear.pt", "sparse_linear.pt",
        ]),
        ("BAAI/bge-reranker-v2-m3", ROOT / "bge-reranker-v2-m3", [
            "config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
            "special_tokens_map.json", "sentencepiece.bpe.model",
        ]),
    ]
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    for repo, base, files in specs:
        if which not in ("all", repo.rsplit("/", 1)[-1]):
            continue
        for f in files:
            fetch_file(repo, f, base / f)


if __name__ == "__main__":
    main()
