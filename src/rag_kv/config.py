"""Configuration models and strategy enums for rag-kv."""

from __future__ import annotations

from enum import Enum
from pathlib import Path

from pydantic import BaseModel, Field, field_validator


class Strategy(str, Enum):
    """KV-cache prefill and reuse strategies."""

    FULL_PREFILL = "full_prefill"
    PREFIX_CACHE = "prefix_cache"
    NAIVE_SPLICE = "naive_splice"
    EPIC = "epic"
    CACHE_BLEND = "cache_blend"
    CACHE_CLIP = "cache_clip"


class EngineConfig(BaseModel):
    """Configuration for the MLX selective-prefill KV engine."""

    model_id: str = "mlx-community/Qwen2.5-7B-Instruct-4bit"
    aux_model_id: str = "mlx-community/Qwen2.5-0.5B-Instruct-4bit"
    recompute_ratio: float = Field(default=0.15, ge=0.0, le=1.0)
    check_layer: int = Field(default=1, ge=1)
    gradual_filter: bool = True
    epic_head_tokens: int | None = Field(default=None, ge=0)
    epic_tail_tokens: int = Field(default=0, ge=0)
    cache_clip_window: int = Field(default=4, ge=1)
    prefix_block_size: int = Field(default=16, ge=1)
    prefix_max_blocks: int = Field(default=4096, ge=1)
    shared_prefix_precompute: bool = True
    max_new_tokens: int = Field(default=64, ge=1)
    kv_ram_budget_bytes: int = Field(default=4 * 1024**3, ge=1024)
    kv_disk_dir: Path = Path(".rag_kv_cache")
    system_prompt: str = (
        "You are a precise technical assistant. Answer questions accurately and concisely "
        "using only the provided context."
    )

    @field_validator("recompute_ratio")
    @classmethod
    def _clamp_ratio(cls, v: float) -> float:
        return max(0.0, min(1.0, float(v)))


class RetrievalConfig(BaseModel):
    """Configuration for document chunking, embedding, and reranking."""

    embed_model: str = "BAAI/bge-small-en-v1.5"
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    use_reranker: bool = True
    top_k_retrieve: int = Field(default=12, ge=1)
    top_k_final: int = Field(default=6, ge=1)
    chunk_size_chars: int = Field(default=1200, ge=100)
    chunk_overlap_chars: int = Field(default=150, ge=0)
