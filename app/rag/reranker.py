"""bge-reranker-v2-m3 via transformers (CrossEncoder-style scoring)."""
from __future__ import annotations

import threading
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from app.config import settings


def reranker_dir() -> Path:
    d = settings.models_dir / settings.reranker_dir
    if not d.exists():
        raise FileNotFoundError(
            f"reranker not found at {d}. Run `python scripts/download_models.py bge-reranker-v2-m3` first."
        )
    return d


class Reranker:
    def __init__(self, device: str | None = None, max_length: int = 512, batch_size: int = 20):
        self.dir = reranker_dir()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_length = max_length
        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.dir))
        self.model = AutoModelForSequenceClassification.from_pretrained(str(self.dir)).to(self.device).eval()

    def score(self, query: str, passages: list[str]) -> list[float]:
        scores: list[float] = []
        with torch.no_grad():
            for i in range(0, len(passages), self.batch_size):
                batch = passages[i : i + self.batch_size]
                pairs = [[query, p] for p in batch]
                enc = self.tokenizer(
                    pairs,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                ).to(self.device)
                logits = self.model(**enc).logits.view(-1).float()
                scores.extend(logits.cpu().tolist())
        return scores


_lock = threading.Lock()
_reranker: Reranker | None = None


def get_reranker() -> Reranker:
    global _reranker
    if _reranker is None:
        with _lock:
            if _reranker is None:
                _reranker = Reranker()
    return _reranker


def reset_reranker() -> None:
    global _reranker
    _reranker = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
