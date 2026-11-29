# rag-swarm (`rag-kv`)

Clean-room **Apple MLX** implementation and benchmark suite for **Part 12: Why RAG Latency Is a Prefill Problem, Not a Retrieval Problem** (*Building RAG Systems*).

It pairs a full local RAG retrieval pipeline (`fastembed` dense embeddings + NumPy cosine search + ONNX cross-encoder reranker) with an Apple Silicon (`mlx` + `mlx-lm`) KV-cache engine supporting **6 prefill and non-prefix KV reuse strategies**: `full_prefill`, `prefix_cache`, `naive_splice`, `epic`, `cache_blend`, and `cache_clip`.

---

## Why Prefill Dominates RAG Latency

In production RAG, teams often optimize vector retrieval, yet retrieval takes **tens of milliseconds** while LLM **prefill** processes 4k–16k retrieved tokens through $O(T^2)$ self-attention across every layer and head—taking **seconds** before the first token appears (`TTFT`).

Standard **prefix caching** (paged 16-token blocks keyed by chained SHA-256 hashes of all preceding tokens) preserves exact output parity, but breaks whenever retrieved chunks change or reorder across requests. Non-prefix chunk KV reuse solves this by precomputing canonical chunk KV states once, re-indexing Rotary Position Embeddings (`RoPE`) to each chunk's target offset at query time, and selectively recomputing only the small fraction of tokens needed to restore cross-chunk attention.

---

## System Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline Ingestion and Pre-Warm"]
        DOCS["Source Docs (.txt and .md)"] --> CHUNK["chunk_document (Char + Overlap)"]
        CHUNK --> EMB1["FastEmbedder (BAAI/bge-small-en-v1.5)"]
        EMB1 --> VEC["VectorIndex (Normalized Cosine Matrix)"]
        CHUNK --> ASM1["PromptAssembler (Isolated Chunk Tokens)"]
        ASM1 --> PRECOMP["MLXModelAdapter.layer_forward_pre_rope (Shared System Prefix)"]
        PRECOMP --> STORE["Two-Tier ChunkKVStore (RAM LRU + .safetensors Disk)"]
    end

    subgraph Online["Online Query and Selective Prefill"]
        Q["User Query"] --> EMB2["Query Embed"]
        EMB2 --> SEARCH["Cosine Search"]
        SEARCH --> RERANK["FastCrossEncoderReranker"]
        RERANK --> ASM2["PromptAssembler (Exact Token Spans)"]
        ASM2 --> ROUTER["SelectivePrefillEngine (6 Strategies)"]
        STORE -->|"Load Pre-RoPE K_raw and V"| ROPE["apply_rope_contiguous (Target Offset)"]
        ROPE --> ROUTER
        ROUTER -->|"Sparse Causal Selective Forward"| KVC["MLX KVCache"]
        KVC --> DEC["decode_greedy (Autoregressive Output)"]
    end
```

---

## Prefix Caching Failure vs. Selective KV Recomputation

```mermaid
flowchart TD
    REQ["Assembled RAG Prompt: System Prefix + Chunks C0..Ck + Query"] --> CHOICE{"Prefill Strategy"}

    CHOICE -->|"full_prefill"| FULL["Recompute All T Tokens Across All Layers (Oracle)"]
    CHOICE -->|"prefix_cache"| PFX["Chained SHA-256 over 16-Token Paged Blocks"]
    PFX -->|"Reordered Chunks"| MISS["Prefix Hash Breaks at First Changed Block (2.3% Hit)"]
    PFX -->|"Identical Leading Chunks"| HIT["Reuse Matching Prefix Blocks (80.9% Hit)"]

    CHOICE -->|"Non-Prefix Reuse"| LOAD["Load Shared-Prefix-Conditioned Chunks and Re-Index Pre-RoPE K_raw"]
    LOAD --> C0["Chunk 0 Matches Oracle Exactly (No Preceding Chunk Drift)"]
    LOAD --> C1["Chunks 1..k Need Cross-Chunk Attention Restoration"]

    C1 -->|"naive_splice (0%)"| NS["Recompute Query Only (Fastest, Quality Drops on Multi-Hop)"]
    C1 -->|"epic (Boundary)"| EP["Recompute Leading/Trailing Tokens of Chunks 1..k (Zero Select Overhead)"]
    C1 -->|"cache_blend (HKVD)"| CB["Run Layer 0 -> Score Layer-1 V Deviation -> Gradual Filter Layers 2..L-1"]
    C1 -->|"cache_clip (Aux 0.5B)"| CC["Aux 0.5B Last-Layer Attn Scores -> Sliding-Window Token Selection"]
```

---

## Implemented Strategies

| Strategy | Key | Reuse Mechanism | Token Selector | Extra Overhead | Best Fit |
|---|---|---|---|---|---|
| Full Prefill | `full_prefill` | None (oracle baseline) | All $T$ tokens | None | Ground-truth quality & latency baseline |
| Paged Prefix Cache | `prefix_cache` | 16-token chained SHA-256 blocks | Unmatched suffix | Block hash lookup | Shared system prompts or static prefixes |
| Naive Splice | `naive_splice` | Shared-prefix chunks + RoPE re-indexing | Query tokens only | KV load + RoPE | Isolated single-chunk lookups |
| EPIC (LegoLink) | `epic` | Precomputed chunks + boundary recompute | Leading/trailing chunk tokens | Negligible | Lowest-overhead cross-chunk restoration |
| CacheBlend (HKVD) | `cache_blend` | Layer-1 High KV Deviation + gradual filter | Top-$r$ V-deviation tokens | Layer 0 on chunks `1..k` + Layer 1 V-proj | Strong speed/accuracy balance without aux model |
| CacheClip | `cache_clip` | Auxiliary model attention + window grouping | Top-$r$ sliding windows (`0.5B` aux) | Aux `0.5B` forward pass | Cross-chunk retrieval attention routing |

---

## Core Engineering Mechanics

### 1. KV Cache Memory Footprint
Per-request KV cache memory scales linearly with sequence length $T$:

$$M = 2 \cdot L \cdot H_{kv} \cdot d_h \cdot T \cdot b$$

For the default `Qwen2.5-7B-Instruct-4bit` geometry ($L = 28$, $H_{kv} = 4$, $d_h = 128$, `fp16` $b = 2$ bytes), `7,430` tokens consume **406.3 MB** of KV cache per request (and a 32-layer, 32-head, `head_dim=128` model at 8,000 tokens requires ~4.0 GiB).

### 2. Canonical Pre-RoPE Storage & Exact RoPE Re-Indexing
Chunks are precomputed once and persisted in [kv_store.py](src/rag_kv/kv_store.py) (`ChunkKVStore`: bounded RAM LRU + `.safetensors` disk backing) as **pre-RoPE keys** ($K_{\text{raw}}$) and values ($V$). At query time, `apply_rope_contiguous` in [model_adapter.py](src/rag_kv/model_adapter.py) rotates $K_{\text{raw}}$ directly to each chunk's target prompt offset $s_c$, while [rope.py](src/rag_kv/rope.py) provides `apply_rope_at_positions` for arbitrary sparse token indices and `shift_rope_keys` for constant-offset key shifts without double-rotating RoPE.

### 3. Shared System-Prefix Conditioning (Attention-Sink Elimination)
Precomputing chunks in isolation creates an artificial **attention sink** at token 0 of every chunk. `Precompute` conditions every chunk on the cached system-prompt prefix (`shared_prefix_precompute=True`), ensuring Chunk 0 matches `full_prefill` to numerical precision and preventing multi-sink drift in deeper layers.

### 4. Why CacheBlend Measures HKVD at Layer 1
At Layer 0, hidden states are raw token embeddings independent of preceding chunks, so $V_0$ deviation is ~0. `SelectivePrefillEngine` runs Layer 0 across `chunks[1:] + query`, computes token-wise $L_2$ value deviation $\|V_1^{\text{new}} - V_1^{\text{cached}}\|_2$ at Layer 1, and optionally applies gradual filtering at Layer 2 (`gradual_filter=True`).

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
