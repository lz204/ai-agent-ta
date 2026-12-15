"""BGE-M3 encoder: dense (CLS + L2) and sparse (lexical weights).

Implemented directly with ``transformers`` so the project does not depend on the
heavy ``FlagEmbedding`` training stack.  The model files are the official
BAAI/bge-m3 checkpoint (``pytorch_model.bin``, tokenizer files),
``sparse_linear.pt`` and ``colbert_linear.pt``.

Dense: last_hidden_state[:, 0] (CLS), L2-normalised.
Sparse: relu(sparse_linear(last_hidden_state)) -> max weight per token id,
        excluding special tokens and padding.
"""
from __future__ import annotations

import os
import threading
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from app.config import settings


def model_dir() -> Path:
    d = settings.models_dir / settings.embedding_model
    if not d.exists():
        raise FileNotFoundError(
            f"BGE-M3 not found at {d}. Run `python scripts/download_models.py bge-m3` first."
        )
    return d


class BGEM3Encoder:
    def __init__(self, device: str | None = None, max_length: int = 512, batch_size: int = 8):
        self.dir = model_dir()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_length = max_length
        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.dir))
        self.model = AutoModel.from_pretrained(str(self.dir)).to(self.device).eval()
        # Keep the sparse head on the same device as the backbone, otherwise
        # CUDA inference fails at `self.sparse_linear(out)` with a device
        # mismatch (the head used to stay on CPU).
        self.sparse_linear = self._load_sparse_linear(self.dir, self.model.config.hidden_size).to(self.device).eval()
        self.special_ids = {
            x
            for x in (
                self.tokenizer.cls_token_id,
                self.tokenizer.eos_token_id,
                self.tokenizer.pad_token_id,
                self.tokenizer.unk_token_id,
            )
            if x is not None
        }

    @staticmethod
    def _load_sparse_linear(path: Path, hidden: int) -> torch.nn.Linear:
        linear = torch.nn.Linear(hidden, 1, bias=False)
        weight_file = path / "sparse_linear.pt"
        if not weight_file.exists():
            raise FileNotFoundError(f"missing {weight_file}")
        state = torch.load(weight_file, map_location="cpu", weights_only=True)
        if isinstance(state, dict):
            weight = state.get("weight")
            if weight is None:
                for k, v in state.items():
                    if hasattr(v, "shape") and v.shape == (1, hidden):
                        weight = v
                        break
            if weight is None:
                weight = next(iter(state.values()))
        else:
            weight = state
        if weight.shape != (1, hidden):
            raise ValueError(f"unexpected sparse_linear shape {tuple(weight.shape)}, expected (1, {hidden})")
        with torch.no_grad():
            linear.weight.copy_(weight.float())
        return linear

    def encode(
        self,
        texts: list[str],
        return_dense: bool = True,
        return_sparse: bool = True,
        batch_size: int | None = None,
    ) -> dict:
        bs = batch_size or self.batch_size
        dense_parts: list[np.ndarray] = []
        sparse_parts: list[dict[str, float]] = []
        self.model.eval()
        for i in range(0, len(texts), bs):
            batch = texts[i : i + bs]
            enc = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                out = self.model(**enc).last_hidden_state
            attn = enc["attention_mask"]
            if return_dense:
                vec = out[:, 0].float()
                vec = torch.nn.functional.normalize(vec, p=2, dim=1)
                dense_parts.append(vec.cpu().numpy())
            if return_sparse:
                weights = torch.relu(self.sparse_linear(out).squeeze(-1)) * attn
                ids = enc["input_ids"].detach().cpu().numpy()
                ws = weights.detach().cpu().numpy()
                for ids_row, w_row in zip(ids, ws):
                    d: dict[str, float] = {}
                    for tid, w in zip(ids_row, w_row):
                        ti = int(tid)
                        if ti in self.special_ids or w <= 1e-6:
                            continue
                        key = str(ti)
                        if w > d.get(key, 0.0):
                            d[key] = float(w)
                    sparse_parts.append(d)
        result: dict = {"texts": texts}
        if return_dense:
            result["dense_vecs"] = np.vstack(dense_parts) if dense_parts else np.zeros((0, 1024), dtype=np.float32)
        if return_sparse:
            result["lexical_weights"] = sparse_parts
        return result

    def encode_queries(self, queries: list[str]) -> dict:
        return self.encode(queries, return_dense=True, return_sparse=True)

    def encode_corpus(self, texts: list[str]) -> dict:
        return self.encode(texts, return_dense=True, return_sparse=True)


_lock = threading.Lock()
_encoder: BGEM3Encoder | None = None


def get_encoder() -> BGEM3Encoder:
    global _encoder
    if _encoder is None:
        with _lock:
            if _encoder is None:
                _encoder = BGEM3Encoder()
    return _encoder


def encoder_loaded() -> bool:
    """True once BGE-M3 is loaded (used by /ready and warm-up reporting)."""
    return _encoder is not None


def reset_encoder() -> None:
    global _encoder
    _encoder = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    enc = get_encoder()
    out = enc.encode(["asyncio.gather 是什么？", "asyncio.gather 并发运行多个协程"])
    print(out["dense_vecs"].shape, list(out["lexical_weights"][0].items())[:5])
