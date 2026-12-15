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
    # original + variants are retrieved and fused with RRF).  Off by default
    # after the held-out ablation: no Recall gain on 36 questions and slightly
    # lower MRR/nDCG, while adding one LLM call per question.  Set
    # MULTI_QUERY_ENABLED=1 to enable; it still fails open on rewriter errors.
    multi_query_enabled: bool = field(
        default_factory=lambda: os.getenv("MULTI_QUERY_ENABLED", "0") == "1"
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
    # Pinned by digest so a retagged python:3.11-slim cannot silently change
    # the grading environment. Update deliberately (and re-run tests) to bump.
    grade_image: str = field(
        default_factory=lambda: os.getenv(
            "GRADE_IMAGE",
            "python:3.11-slim@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34",
        )
    )
    grade_timeout_ms: int = field(default_factory=lambda: int(os.getenv("GRADE_TIMEOUT_MS", "10000")))
    grade_allow_subprocess: bool = field(
        default_factory=lambda: os.getenv("GRADE_ALLOW_SUBPROCESS", "0") == "1"
    )
    # eval
    eval_mode: bool = field(default_factory=lambda: os.getenv("EVAL_MODE", "0") == "1")
    # Runtime protection: per-user sliding-window limit, concurrent stream cap,
    # rolling 24h token budget, and maximum accepted message length.
    rate_limit_per_minute: int = field(
        default_factory=lambda: int(os.getenv("RATE_LIMIT_PER_MINUTE", "20"))
    )
    max_concurrent_streams_per_user: int = field(
        default_factory=lambda: int(os.getenv("MAX_CONCURRENT_STREAMS_PER_USER", "2"))
    )
    token_budget_per_user: int = field(
        default_factory=lambda: int(os.getenv("TOKEN_BUDGET_PER_USER", "200000"))
    )
    max_message_chars: int = field(
        default_factory=lambda: int(os.getenv("MAX_MESSAGE_CHARS", "8000"))
    )
    # Model warm-up: loading BGE-M3 takes tens of seconds on CPU.  On by
    # default so /ready does not stay 503 forever behind a readiness probe that
    # receives no traffic.  Set WARMUP_MODELS=0 for fast local startup (then
    # /ready is 503 until a request lazily loads the encoder).
    warmup_models: bool = field(default_factory=lambda: os.getenv("WARMUP_MODELS", "1") == "1")
    # Secure cookie flag should be 1 behind HTTPS.
    cookie_secure: bool = field(default_factory=lambda: os.getenv("COOKIE_SECURE", "0") == "1")
    checkpoint_backend: str = field(default_factory=lambda: os.getenv("CHECKPOINT_BACKEND", "sqlite"))
    postgres_uri: str = field(default_factory=lambda: os.getenv("POSTGRES_URI", ""))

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
