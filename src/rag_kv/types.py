"""Core data structures for documents, prompts, timings, and results."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, Field

from rag_kv.config import Strategy


class Document(BaseModel):
    """Source document prior to chunking."""

    doc_id: str
    title: str = ""
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class Chunk(BaseModel):
    """Deterministic text chunk with content hash."""

    chunk_id: str
    doc_id: str
    text: str
    chunk_hash: str
    chunk_index: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievedChunk(BaseModel):
    """Retrieved chunk with dense/reranker scores."""

    chunk: Chunk
    dense_score: float = 0.0
    rerank_score: float | None = None


@dataclass
class AssembledPrompt:
    """Tokenized prompt layout preserving exact chunk boundaries and spans."""

    prefix_tokens: list[int]
    prefix_hash: str
    chunk_ids: list[str]
    chunk_hashes: list[str]
    chunk_tokens_list: list[list[int]]
    chunk_spans: list[tuple[int, int]]
    query_tokens: list[int]
    query_span: tuple[int, int]
    full_tokens: list[int]

    @property
    def total_tokens(self) -> int:
        return len(self.full_tokens)


class StageTimings(BaseModel):
    """End-to-end latency breakdown in milliseconds."""

    embed_ms: float = 0.0
    search_ms: float = 0.0
    rerank_ms: float = 0.0
    kv_load_ms: float = 0.0
    select_ms: float = 0.0
    prefill_ms: float = 0.0
    ttft_ms: float = 0.0
    decode_ms: float = 0.0
    total_ms: float = 0.0


class LayerDriftMetrics(BaseModel):
    """Per-layer KV cache divergence relative to the full-prefill oracle."""

    layer_idx: int
    k_l2: float
    v_l2: float
    k_rel_l2: float
    v_rel_l2: float
    k_cosine: float
    v_cosine: float


@dataclass
class PrefillResult:
    """Internal result from executing a prefill strategy."""

    strategy: Strategy
    first_logits: Any
    kv_cache: list[Any]
    timings: StageTimings
    recomputed_tokens: int
    total_tokens: int
    prefix_matched_tokens: int = 0
    selected_indices: list[int] = field(default_factory=list)
    cache_source_counts: dict[str, int] = field(default_factory=dict)
    captured_kv: list[tuple[Any, Any]] | None = None


class GenerationResult(BaseModel):
    """Serializable output from full RAG or prefill+decode generation."""

    strategy: Strategy
    answer_text: str
    generated_tokens: list[int] = Field(default_factory=list)
    timings: StageTimings
    total_input_tokens: int
    recomputed_tokens: int
    recompute_ratio_actual: float
    prefix_matched_tokens: int = 0
    selected_indices: list[int] = Field(default_factory=list)
    cache_source_counts: dict[str, int] = Field(default_factory=dict)
    kv_memory_bytes: int = 0
    first_token_logits: list[float] | None = None
    extra: dict[str, Any] = Field(default_factory=dict)
