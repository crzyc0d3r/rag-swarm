# RAG Swarm | KV cache reuse on Apple Silicon

Clean-room **Apple MLX** implementation and benchmark suite for **Part 12: Why RAG Latency Is a Prefill Problem, Not a Retrieval Problem** (*Building RAG Systems*).

It pairs a full local RAG retrieval pipeline (`fastembed` dense embeddings + NumPy cosine search + ONNX cross-encoder reranker) with an Apple Silicon (`mlx` + `mlx-lm`) KV-cache engine supporting **6 prefill and non-prefix KV reuse strategies**: `full_prefill`, `prefix_cache`, `naive_splice`, `epic`, `cache_blend`, and `cache_clip`.

---

## Why Prefill Dominates RAG Latency

In the [saved benchmark](reports/live_benchmark/report.md), retrieval took
101.7 ms and full prefill took 2,416.5 ms. Prefill accounts for 96% of the
time to first token in that run. Standard dense self-attention has a
quadratic term $`O(T^2)`$ in the prompt length $`T`$.

A prefix cache reuses complete 16-token blocks up to the first mismatch.
Reordering retrieved chunks can invalidate the entire suffix. The other
strategies cache chunks separately, rotate keys to their new positions and
choose how many tokens to recompute to recover cross-chunk attention.
The benchmark tracks answer quality alongside latency.

---

## System Architecture

![RAG Swarm | KV cache reuse on Apple Silicon · Architecture and data flow](docs/architecture.svg)

---

## Prefix Caching Failure vs. Selective KV Recomputation

![How prefix caching and selective key and value recomputation handle a retrieved prompt.](docs/cache-reuse.svg)

---

## Implemented Strategies

| Strategy | Key | Reuse Mechanism | Token Selector | Extra Overhead | Best Fit |
|---|---|---|---|---|---|
| Full Prefill | `full_prefill` | None (oracle baseline) | All $`T`$ tokens | None | Ground-truth quality & latency baseline |
| Paged Prefix Cache | `prefix_cache` | 16-token chained SHA-256 blocks | Unmatched suffix | Block hash lookup | Shared system prompts or static prefixes |
| Naive Splice | `naive_splice` | Shared-prefix chunks + RoPE re-indexing | Query tokens only | KV load + RoPE | Isolated single-chunk lookups |
| EPIC (LegoLink) | `epic` | Precomputed chunks + boundary recompute | Leading/trailing chunk tokens | Negligible | Lowest-overhead cross-chunk restoration |
| CacheBlend (HKVD) | `cache_blend` | Layer-1 High KV Deviation + gradual filter | Top $`r`$ V-deviation tokens | Layer 0 on chunks `1..k` + Layer 1 V-proj | Strong speed/accuracy balance without aux model |
| CacheClip | `cache_clip` | Auxiliary model attention + window grouping | Top $`r`$ sliding windows (`0.5B` aux) | Aux `0.5B` forward pass | Cross-chunk retrieval attention routing |

---

## Core Engineering Mechanics

### 1. KV Cache Memory Footprint
For $`L`$ layers, $`H_{\mathrm{kv}}`$ key/value heads, head dimension $`d_h`$ and $`b`$ bytes per element, storing keys and values for $`T`$ tokens takes the following number of bytes.

```math
M = 2 \cdot L \cdot H_{\mathrm{kv}} \cdot d_h \cdot T \cdot b
```

For the default `Qwen2.5-7B-Instruct-4bit` geometry ($`L = 28`$, $`H_{\mathrm{kv}} = 4`$, $`d_h = 128`$, `fp16` $`b = 2`$ bytes), `7,430` tokens consume **406.3 MiB** (426,065,920 bytes) of KV cache per request. With 32 layers, 32 KV heads and the same head dimension and precision, 8,000 tokens require about **3.91 GiB**.

### 2. Canonical Pre-RoPE Storage & Exact RoPE Re-Indexing
Chunks are precomputed once and persisted in [kv_store.py](src/rag_kv/kv_store.py) (`ChunkKVStore`: bounded RAM LRU + `.safetensors` disk backing) as **pre-RoPE keys** ($`K_{\text{raw}}`$) and values ($`V`$). At query time, `apply_rope_contiguous` in [model_adapter.py](src/rag_kv/model_adapter.py) rotates $`K_{\text{raw}}`$ directly to each chunk's target prompt offset $`s_c`$, while [rope.py](src/rag_kv/rope.py) provides `apply_rope_at_positions` for arbitrary sparse token indices and `shift_rope_keys` for constant-offset key shifts without double-rotating RoPE.

### 3. Shared System-Prefix Conditioning (Attention-Sink Elimination)
Precomputing chunks in isolation creates an artificial **attention sink** at token 0 of every chunk. `Precompute` conditions every chunk on the cached system-prompt prefix (`shared_prefix_precompute=True`), ensuring Chunk 0 matches `full_prefill` to numerical precision and preventing multi-sink drift in deeper layers.

### 4. Why CacheBlend Measures HKVD at Layer 1
At Layer 0, hidden states are raw token embeddings independent of preceding chunks, so $`V_0`$ deviation is approximately zero. `SelectivePrefillEngine` runs Layer 0 across `chunks[1:] + query`, computes token-wise $`L_2`$ value deviation $`\|V_1^{\text{new}} - V_1^{\text{cached}}\|_2`$ at Layer 1, and optionally applies gradual filtering at Layer 2 (`gradual_filter=True`).

### 5. Token-Boundary-Safe Prompt Assembly
`PromptAssembler` in [pipeline.py](src/rag_kv/pipeline.py) tokenizes the system prefix, each chunk (wrapped in `"\n---\n" + chunk + "\n"`), and the user query independently (`add_special_tokens=False`) and concatenates token IDs directly—eliminating BPE cross-boundary token merges.

---

## Live Benchmark Results (Apple M4 Max, 36 GB)

Measured with `mlx-community/Qwen2.5-7B-Instruct-4bit` and `mlx-community/Qwen2.5-0.5B-Instruct-4bit` at `recompute_ratio=0.15` (full raw metrics in [reports/live_benchmark/report.md](reports/live_benchmark/report.md) and [reports/live_benchmark/results.json](reports/live_benchmark/results.json)).

### End-to-End Multi-Hop RAG Latency & Quality

| Strategy | Retrieval (ms) | KV Load (ms) | Select (ms) | Prefill (ms) | TTFT (ms) | Speedup | Contains | F1 | Top-1 Agree |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `full_prefill` | 101.7 | 0.0 | 0.0 | 2416.5 | 2518.2 | 1.00x | 0.88 | 0.31 | 1.00 |
| `prefix_cache` | 101.7 | 2.4 | 0.0 | 2728.0 | 2832.1 | 0.89x | 0.88 | 0.31 | 1.00 |
| `naive_splice` | 101.7 | 6.9 | 0.0 | 218.4 | 327.0 | 7.70x | 0.88 | 0.58 | 0.50 |
| `epic` | 101.7 | 5.4 | 0.0 | 662.6 | 769.7 | 3.27x | 1.00 | 0.35 | 0.75 |
| `cache_blend` | 101.7 | 6.1 | 10.9 | 768.2 | 886.8 | 2.84x | 0.88 | 0.39 | 0.25 |
| `cache_clip` | 101.7 | 6.4 | 299.6 | 757.9 | 1165.5 | 2.16x | 0.75 | 0.15 | 0.75 |

- **Retrieval vs. Prefill**: Embedding (`4.1 ms`) + vector search (`0.1 ms`) + cross-encoder reranking (`97.5 ms`) totaled **101.7 ms** (4% of `full_prefill` TTFT), while prefill compute took **2,416.5 ms** (96%).
- **Two-Tier Chunk KV Load**: RAM LRU hit measured **10.28 ms** vs. **10.99 ms** for cold-RAM `.safetensors` disk reload.

![Stage Latency Breakdown](reports/live_benchmark/plots/stage_latency_breakdown.png)

### Reordered-Chunk Prefix-Thrash Test

| Query Ordering | Prefix Cache Hit | Prefix TTFT (ms) | CacheBlend Reuse | CacheBlend TTFT (ms) |
|---|---:|---:|---:|---:|
| Cold baseline `[0,1,2,3,4,5]` | 0.0% | 3586.7 | 87.5% | 818.2 |
| 5/6 prefix match `[0,1,2,3,4,6]` | 80.9% | 684.2 | 87.5% | 799.3 |
| Reversed order `[5,4,3,2,1,0]` | 2.3% | 3614.6 | 87.5% | 1132.0 |
| Front-rotated `[1,2,3,4,5,0]` | 2.3% | 3082.3 | 87.6% | 711.4 |
| Shuffled `[3,0,5,2,4,1]` | 2.3% | 3468.2 | 87.5% | 659.5 |
| 1-chunk front-insert `[7,0,1,2,3,4]` | 2.3% | 3280.3 | 87.5% | 690.6 |

### Context-Length Scaling & 2-Hop NIAH (`1,408` -> `7,430` Tokens)

At **7,430 input tokens** (`406.3 MB` KV cache):
- `full_prefill`: **16,679.9 ms** (`1.00x`, `1.00` Contains)
- `naive_splice`: **220.7 ms** (`75.58x`, **0.00 Contains** — cross-chunk multi-hop needle fails without recomputation)
- `cache_blend`: **3,179.4 ms** (**5.25x**, **1.00 Contains**)
- `epic`: **3,332.6 ms** (**5.01x**, **1.00 Contains**)
- `cache_clip`: **3,831.7 ms** (**4.35x**, **1.00 Contains**)

![TTFT Scaling Curve](reports/live_benchmark/plots/ttft_scaling_curve.png)

### Per-Layer KV Cache Drift & Speed-vs-Quality Pareto

| Method | Mean K Rel-L2 | Mean V Rel-L2 | Mean K Cosine | Mean V Cosine | Selected Tokens |
|---|---:|---:|---:|---:|---:|
| `naive_splice_no_prefix` | 0.4153 | 0.6660 | 0.8850 | 0.7178 | 0 |
| `naive_splice` | 0.3975 | 0.6538 | 0.8962 | 0.7300 | 0 |
| `epic` | 0.3777 | 0.6251 | 0.9076 | 0.7545 | 165 |
| `cache_blend` | 0.3771 | 0.6231 | 0.9068 | 0.7546 | 165 |
| `cache_clip` | 0.3797 | 0.6263 | 0.9064 | 0.7537 | 165 |

![Layer-Wise KV Drift](reports/live_benchmark/plots/layer_kv_drift.png)

![Speed vs Quality Pareto](reports/live_benchmark/plots/pareto_speed_quality.png)

---

## Project Layout

```text
rag-swarm/
├── pyproject.toml
├── uv.lock
├── examples/sample_docs/          # Sample markdown corpus for CLI smoke tests
├── reports/live_benchmark/        # Saved report.md, results.json, and 4 PNG plots
├── src/rag_kv/
│   ├── config.py                  # Strategy enum, EngineConfig, RetrievalConfig
│   ├── types.py                   # Prompt spans, stage timings, drift & generation results
│   ├── rope.py                    # Arbitrary-position RoPE & constant-offset key shifting
│   ├── model_adapter.py           # MLX layer-level pre-RoPE, selective forward & greedy decode
│   ├── kv_store.py                # RAM LRU + .safetensors disk ChunkKVStore & PagedPrefixCache
│   ├── strategies.py              # SelectivePrefillEngine (all 6 strategies)
│   ├── retrieval.py               # Chunking, FastEmbedder, HashEmbedder, VectorIndex, Reranker
│   ├── pipeline.py                # Boundary-safe PromptAssembler & RagPipeline
│   ├── metrics.py                 # KV drift, logit KL/top-k, EM, Contains, F1, ROUGE-L, Jaccard
│   ├── datasets.py                # Multi-hop QA, prefix-thrash, and 2-hop NIAH scaling suites
│   ├── benchmarks.py              # BenchmarkSuiteRunner
│   ├── reporting.py               # Matplotlib plots, Rich tables, Markdown report writer
│   └── cli.py                     # Typer CLI (rag-kv)
└── tests/                         # Offline synthetic 4-layer Qwen2 MLX test suite (18 tests)
```

---

## Installation

Requires macOS on Apple Silicon (M-series) and Python 3.12 (`uv` manages the pinned `.python-version` automatically):

```bash
uv sync --python 3.12
```

---

## CLI Reference

```bash
# Ingest a directory of .txt/.md files and prewarm persistent chunk KV caches
uv run rag-kv ingest examples/sample_docs \
  --model mlx-community/Qwen2.5-7B-Instruct-4bit \
  --cache-dir .rag_kv_cache

# Query across one strategy or all 6 side-by-side
uv run rag-kv query "Which emergency port must Helios-Ingest bind its recovery drain socket to?" \
  --docs examples/sample_docs \
  --strategy all \
  --recompute-ratio 0.15 \
  --cache-dir .rag_kv_cache

# Run benchmark suites (all | multihop | prefix_thrash | scaling | drift | pareto)
uv run rag-kv benchmark \
  --suite all \
  --scaling-lengths 2048,4096,8192 \
  --recompute-ratio 0.15 \
  --output-dir reports/live_benchmark

# Inspect or clear persisted .safetensors chunk KV caches
uv run rag-kv cache-stats --cache-dir .rag_kv_cache
uv run rag-kv cache-clear --cache-dir .rag_kv_cache
```

---

## Tests & Lint

```bash
uv run ruff check src tests
uv run pytest -v
```
