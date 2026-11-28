# rag-swarm (`rag-kv`)

Clean-room Apple MLX implementation of **Part 12: Why RAG Latency Is a Prefill Problem, Not a Retrieval Problem** from *Building RAG Systems*.

## Why Prefill Dominates RAG Latency

In a typical RAG request:
- Query embedding, vector search, and cross-encoder reranking take **tens of milliseconds**.
- LLM **prefill** processes 4k–16k retrieved tokens through $O(T^2)$ attention across every layer and head, taking **seconds** before the first token appears (`TTFT`).
- Standard **prefix caching** (16-token paged blocks with chained SHA-256 hashes) breaks whenever retrieved chunks change or reorder across requests.

This package implements a full local RAG pipeline (`fastembed` + NumPy cosine index + cross-encoder reranker) paired with an Apple MLX KV-cache engine supporting **6 prefill strategies**:

1. `full_prefill` — full causal prefill (oracle baseline)
2. `prefix_cache` — 16-token paged blocks with chained SHA-256 prefix hashing
3. `naive_splice` — precomputed chunk KVs (canonical pre-RoPE keys re-indexed to target positions + shared system prefix conditioning) + query-only prefill
4. `epic` — LegoLink chunk-boundary selective recomputation (zero check-layer overhead)
5. `cache_blend` — Layer-1 HKVD (High KV Deviation) selective recomputation with gradual filtering
6. `cache_clip` — auxiliary `0.5B` model last-layer attention scoring + sliding-window grouping

## KV Cache Memory & RoPE Mechanics

Per-request KV cache footprint scales linearly with context length $T$:

$$M = 2 \cdot L \cdot H_{kv} \cdot d_h \cdot T \cdot b$$

Chunks are precomputed once with canonical **pre-RoPE keys** ($K_{\text{raw}}$) conditioned on the shared system prefix (eliminating duplicate attention sinks) and stored in a two-tier **RAM LRU + `.safetensors` disk store**. At query time, $K_{\text{raw}}$ is rotated directly to each chunk's target offset in the assembled prompt without double-rotating RoPE.

## Installation

```bash
uv sync --python 3.12
```

## CLI Usage

```bash
# 1. Ingest documents and prewarm persistent chunk KV caches
uv run rag-kv ingest examples/sample_docs

# 2. Query across one or all 6 strategies
uv run rag-kv query "Which emergency port must Helios-Ingest bind its recovery drain socket to?" \
  --docs examples/sample_docs --strategy all

# 3. Run the full benchmark suite (multihop, prefix_thrash, scaling, drift, pareto)
uv run rag-kv benchmark --suite all --scaling-lengths 2048,4096,8192 --output-dir reports/live_benchmark

# 4. Inspect or clear persisted chunk KV caches
uv run rag-kv cache-stats
uv run rag-kv cache-clear
```

## Tests & Lint

```bash
uv run ruff check src tests
uv run pytest -v
```
