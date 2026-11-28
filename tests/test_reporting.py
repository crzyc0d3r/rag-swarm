"""Unit tests for Matplotlib PNG chart generation and Markdown reporting."""

from __future__ import annotations

from pathlib import Path

from rag_kv.reporting import generate_plots, write_markdown_report


def test_generate_plots_and_markdown_report(tmp_path: Path) -> None:
    mock_results = {
        "meta": {
            "model_id": "test-model",
            "aux_model_id": "test-aux",
            "recompute_ratio": 0.15,
            "num_layers": 4,
            "num_kv_heads": 2,
            "head_dim": 16,
            "timestamp": "2026-11-28T00:00:00Z",
        },
        "multihop": {
            "strategies": {
                "full_prefill": {
                    "mean_timings": {
                        "embed_ms": 5.0,
                        "search_ms": 1.0,
                        "rerank_ms": 20.0,
                        "kv_load_ms": 0.0,
                        "select_ms": 0.0,
                        "prefill_ms": 1200.0,
                        "decode_ms": 200.0,
                    },
                    "mean_ttft_ms": 1226.0,
                    "speedup_vs_full": 1.0,
                    "contains": 1.0,
                    "f1": 0.9,
                    "top1_match": 1.0,
                },
                "cache_blend": {
                    "mean_timings": {
                        "embed_ms": 5.0,
                        "search_ms": 1.0,
                        "rerank_ms": 20.0,
                        "kv_load_ms": 15.0,
                        "select_ms": 12.0,
                        "prefill_ms": 380.0,
                        "decode_ms": 200.0,
                    },
                    "mean_ttft_ms": 433.0,
                    "speedup_vs_full": 2.83,
                    "contains": 1.0,
                    "f1": 0.88,
                    "top1_match": 0.95,
                },
            },
            "storage_tier_comparison": {
                "ram_hit_kv_load_ms": 4.2,
                "disk_hit_kv_load_ms": 21.5,
            },
        },
        "prefix_thrash": {
            "cases": [
                {
                    "case_id": "pt_0",
                    "label": "Cold",
                    "total_tokens": 1000,
                    "strategies": {
                        "prefix_cache": {"prefix_hit_ratio": 0.0, "ttft_ms": 1200.0},
                        "cache_blend": {"chunk_reuse_ratio": 0.85, "ttft_ms": 400.0},
                    },
                }
            ]
        },
        "scaling": {
            "lengths": [2048, 4096],
            "actual_tokens": [2048, 4096],
            "kv_memory_mb": [224.0, 448.0],
            "series": {
                "full_prefill": [
                    {"actual_tokens": 2048, "kv_memory_mb": 224.0, "ttft_ms": 800.0, "speedup_vs_full": 1.0, "contains": 1.0},
                    {"actual_tokens": 4096, "kv_memory_mb": 448.0, "ttft_ms": 2100.0, "speedup_vs_full": 1.0, "contains": 1.0},
                ],
                "cache_blend": [
                    {"actual_tokens": 2048, "kv_memory_mb": 224.0, "ttft_ms": 320.0, "speedup_vs_full": 2.5, "contains": 1.0},
                    {"actual_tokens": 4096, "kv_memory_mb": 448.0, "ttft_ms": 680.0, "speedup_vs_full": 3.09, "contains": 1.0},
                ],
            },
        },
        "layer_drift": {
            "num_layers": 4,
            "methods": {
                "naive_splice": {
                    "layers": [
                        {"layer_idx": i, "v_rel_l2": 0.1 * (i + 1), "v_cosine": 0.99 - 0.05 * i}
                        for i in range(4)
                    ],
                    "mean_k_rel_l2": 0.2,
                    "mean_v_rel_l2": 0.25,
                    "mean_k_cosine": 0.92,
                    "mean_v_cosine": 0.91,
                    "selected_count": 0,
                },
                "cache_blend": {
                    "layers": [
                        {"layer_idx": i, "v_rel_l2": 0.03 * (i + 1), "v_cosine": 0.995 - 0.01 * i}
                        for i in range(4)
                    ],
                    "mean_k_rel_l2": 0.05,
                    "mean_v_rel_l2": 0.075,
                    "mean_k_cosine": 0.985,
                    "mean_v_cosine": 0.98,
                    "selected_count": 40,
                },
            },
            "selection_overlap": {"cache_blend_vs_cache_clip_jaccard": 0.42},
        },
        "pareto": {
            "ratios": [0.0, 0.15],
            "points": [
                {"strategy": "cache_blend", "ratio": 0.0, "speedup_vs_full": 4.2, "f1": 0.4, "top1_match": 0.5},
                {"strategy": "cache_blend", "ratio": 0.15, "speedup_vs_full": 2.8, "f1": 0.88, "top1_match": 0.95},
            ],
        },
    }

    plots = generate_plots(mock_results, tmp_path / "plots")
    assert len(plots) == 4
    for p in plots:
        assert p.exists() and p.stat().st_size > 1000

    report = write_markdown_report(mock_results, tmp_path, plot_paths=plots)
    assert report.exists()
    content = report.read_text(encoding="utf-8")
    assert "stage_latency_breakdown.png" in content
    assert "cache_blend" in content
