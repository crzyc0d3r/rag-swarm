# RAG Prefill & Non-Prefix KV Cache Reuse Benchmark Report

- **Model**: `mlx-community/Qwen2.5-7B-Instruct-4bit`
- **Auxiliary Model (CacheClip)**: `mlx-community/Qwen2.5-0.5B-Instruct-4bit`
- **Recompute Ratio**: `0.15`
- **Geometry**: `28 layers`, `4 KV heads`, `head_dim=128`
- **Generated (UTC)**: `2026-11-28T18:52:47.480469+00:00`

## 1. End-to-End Multi-Hop RAG Latency & Quality

| Strategy | Embed (ms) | Search (ms) | Rerank (ms) | KV Load (ms) | Select (ms) | Prefill (ms) | TTFT (ms) | Speedup | Contains | F1 | Top-1 Agree |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `full_prefill` | 4.1 | 0.1 | 97.5 | 0.0 | 0.0 | 2416.5 | 2518.2 | 1.00x | 0.88 | 0.31 | 1.00 |
| `prefix_cache` | 4.1 | 0.1 | 97.5 | 2.4 | 0.0 | 2728.0 | 2832.1 | 0.89x | 0.88 | 0.31 | 1.00 |
| `naive_splice` | 4.1 | 0.1 | 97.5 | 6.9 | 0.0 | 218.4 | 327.0 | 7.70x | 0.88 | 0.58 | 0.50 |
| `epic` | 4.1 | 0.1 | 97.5 | 5.4 | 0.0 | 662.6 | 769.7 | 3.27x | 1.00 | 0.35 | 0.75 |
| `cache_blend` | 4.1 | 0.1 | 97.5 | 6.1 | 10.9 | 768.2 | 886.8 | 2.84x | 0.88 | 0.39 | 0.25 |
| `cache_clip` | 4.1 | 0.1 | 97.5 | 6.4 | 299.6 | 757.9 | 1165.5 | 2.16x | 0.75 | 0.15 | 0.75 |

- **Two-tier Chunk KV Load**: RAM hit `10.28 ms` vs Cold-RAM Disk `.safetensors` hit `10.99 ms`.

## 2. Reordered-Chunk Prefix-Thrash Test

| Query Ordering | Prefix Cache Hit | Prefix TTFT (ms) | CacheBlend Reuse | CacheBlend TTFT (ms) |
|---|---:|---:|---:|---:|
| Cold baseline [0,1,2,3,4,5] | 0.0% | 3586.7 | 87.5% | 818.2 |
| 5/6 prefix match [0,1,2,3,4,6] | 80.9% | 684.2 | 87.5% | 799.3 |
| Reversed order [5,4,3,2,1,0] | 2.3% | 3614.6 | 87.5% | 1132.0 |
| Front-rotated [1,2,3,4,5,0] | 2.3% | 3082.3 | 87.6% | 711.4 |
| Shuffled [3,0,5,2,4,1] | 2.3% | 3468.2 | 87.5% | 659.5 |
| 1-chunk front-insert [7,0,1,2,3,4] | 2.3% | 3280.3 | 87.5% | 690.6 |

## 3. Context-Length Scaling & 2-Hop NIAH

| Strategy | Tokens | KV Cache (MB) | TTFT (ms) | Speedup | Contains |
|---|---:|---:|---:|---:|---:|
| `full_prefill` | 1408 | 77.0 | 3016.2 | 1.00x | 1.00 |
| `full_prefill` | 3260 | 178.3 | 7011.2 | 1.00x | 1.00 |
| `full_prefill` | 7430 | 406.3 | 16679.9 | 1.00x | 1.00 |
| `prefix_cache` | 1408 | 77.0 | 3130.1 | 0.96x | 1.00 |
| `prefix_cache` | 3260 | 178.3 | 7211.7 | 0.97x | 1.00 |
| `prefix_cache` | 7430 | 406.3 | 16514.2 | 1.01x | 1.00 |
| `naive_splice` | 1408 | 77.0 | 169.1 | 17.84x | 1.00 |
| `naive_splice` | 3260 | 178.3 | 176.2 | 39.79x | 1.00 |
| `naive_splice` | 7430 | 406.3 | 220.7 | 75.58x | 0.00 |
| `epic` | 1408 | 77.0 | 497.9 | 6.06x | 1.00 |
| `epic` | 3260 | 178.3 | 1082.0 | 6.48x | 1.00 |
| `epic` | 7430 | 406.3 | 3332.6 | 5.01x | 1.00 |
| `cache_blend` | 1408 | 77.0 | 651.2 | 4.63x | 1.00 |
| `cache_blend` | 3260 | 178.3 | 1351.8 | 5.19x | 1.00 |
| `cache_blend` | 7430 | 406.3 | 3179.4 | 5.25x | 1.00 |
| `cache_clip` | 1408 | 77.0 | 773.2 | 3.90x | 1.00 |
| `cache_clip` | 3260 | 178.3 | 1509.1 | 4.65x | 1.00 |
| `cache_clip` | 7430 | 406.3 | 3831.7 | 4.35x | 1.00 |

## 4. Per-Layer KV Cache Drift vs Full Prefill

| Method | Mean K Rel-L2 | Mean V Rel-L2 | Mean K Cosine | Mean V Cosine | Selected Tokens |
|---|---:|---:|---:|---:|---:|
| `naive_splice_no_prefix` | 0.4153 | 0.6660 | 0.8850 | 0.7178 | 0 |
| `naive_splice` | 0.3975 | 0.6538 | 0.8962 | 0.7300 | 0 |
| `epic` | 0.3777 | 0.6251 | 0.9076 | 0.7545 | 165 |
| `cache_blend` | 0.3771 | 0.6231 | 0.9068 | 0.7546 | 165 |
| `cache_clip` | 0.3797 | 0.6263 | 0.9064 | 0.7537 | 165 |

- **Selection Jaccard (`cache_blend` vs `cache_clip`)**: `0.104`

## 5. Visualizations

![stage_latency_breakdown](plots/stage_latency_breakdown.png)

![ttft_scaling_curve](plots/ttft_scaling_curve.png)

![layer_kv_drift](plots/layer_kv_drift.png)

![pareto_speed_quality](plots/pareto_speed_quality.png)
