"""Central configuration for the AI Agent TA project.

Every path is derived from the project root so the app works regardless of the
current working directory.  Nothing secret lives here: secrets come from the
environment (a local .env is loaded by ``load_dotenv``).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def _env_path(name: str, default: str) -> Path:
    value = os.getenv(name, default)
    p = Path(value)
    return p if p.is_absolute() else ROOT / p


@dataclass(frozen=True)
class Settings:
    data_dir: Path = field(default_factory=lambda: _env_path("DATA_DIR", "data"))
    knowledge_dir: Path = field(default_factory=lambda: _env_path("KNOWLEDGE_DIR", "knowledge"))
    models_dir: Path = field(default_factory=lambda: _env_path("MODELS_DIR", "models"))
    model_name: str = field(default_factory=lambda: os.getenv("MODEL_NAME", "deepseek-chat"))
    base_url: str = field(default_factory=lambda: os.getenv("OPENAI_BASE_URL", "https://api.deepseek.com"))
    api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    temperature: float = 0.0
    # RAG / evaluation
    embedding_model: str = field(default_factory=lambda: os.getenv("EMBEDDING_MODEL", "bge-m3"))
    reranker_model: str = field(default_factory=lambda: os.getenv("RERANKER_MODEL", "bge-reranker-v2-m3"))
    reranker_dir: str = field(default_factory=lambda: os.getenv("RERANKER_DIR", "bge-reranker-v2-m3"))
    # Multi-query rewriting (one LLM call generates up to 3 variants; the
    # original + variants are retrieved and fused with RRF).  Enabled by
    # default now that it is wired end to end; set MULTI_QUERY_ENABLED=0 to
    # disable.  It costs one extra LLM call per question and fails open
    # (rewriter errors -> original query only).
    multi_query_enabled: bool = field(
        default_factory=lambda: os.getenv("MULTI_QUERY_ENABLED", "1") == "1"
    )
    # Measured on the 100-question eval set: rerank lowered Recall@5 from 1.00 to
    # 0.91 and takes ~17s per query on CPU.  Kept available (RERANK_ENABLED=1)
    # for experiments on better-labelled evaluation sets, off by default.
    rerank_enabled: bool = field(default_factory=lambda: os.getenv("RERANK_ENABLED", "0") == "1")
    top_k_retrieval: int = 20
    top_k_final: int = 5
    rrf_k: int = 60
    # Parallel Send review: how many due questions to ask in one batch.
    review_batch_size: int = field(default_factory=lambda: int(os.getenv("REVIEW_BATCH_SIZE", "3")))
    # grading sandbox
    grade_image: str = field(default_factory=lambda: os.getenv("GRADE_IMAGE", "python:3.11-slim"))
    grade_timeout_ms: int = field(default_factory=lambda: int(os.getenv("GRADE_TIMEOUT_MS", "10000")))
    grade_allow_subprocess: bool = field(
        default_factory=lambda: os.getenv("GRADE_ALLOW_SUBPROCESS", "0") == "1"
    )
    # eval
    eval_mode: bool = field(default_factory=lambda: os.getenv("EVAL_MODE", "0") == "1")

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "ta.sqlite"

    @property
    def checkpoint_path(self) -> Path:
        return self.data_dir / "checkpoints.sqlite"

    @property
    def dense_path(self) -> Path:
        return self.index_dir / "dense.npy"

    @property
    def chunks_path(self) -> Path:
        return self.index_dir / "chunks.jsonl"

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.index_dir.mkdir(parents=True, exist_ok=True)


settings = Settings()
