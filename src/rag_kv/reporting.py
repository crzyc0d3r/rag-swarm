"""Matplotlib plots, Rich console tables, and Markdown benchmark reports."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from rich.console import Console
from rich.table import Table

_COLORS = {
    "full_prefill": "#1f2937",
    "prefix_cache": "#6b7280",
    "naive_splice": "#dc2626",
    "naive_splice_no_prefix": "#991b1b",
    "epic": "#d97706",
    "cache_blend": "#2563eb",
    "cache_clip": "#059669",
}

_LABELS = {
    "full_prefill": "Full Prefill (Oracle)",
    "prefix_cache": "Prefix Cache (16-tok)",
    "naive_splice": "Naive Splice (RoPE)",
    "naive_splice_no_prefix": "Naive Splice (No Prefix / Sink)",
    "epic": "EPIC (Boundary)",
    "cache_blend": "CacheBlend (HKVD)",
    "cache_clip": "CacheClip (Aux Attn)",
}


def generate_plots(results: dict[str, Any], plots_dir: Path) -> list[Path]:
    """Generate diagnostic PNG charts from benchmark results."""
    out_dir = Path(plots_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "figure.facecolor": "white",
        }
    )

    # 1. Stage Latency Breakdown
    if "multihop" in results and results["multihop"].get("strategies"):
        strats_dict = results["multihop"]["strategies"]
        strat_keys = list(strats_dict.keys())
        x = np.arange(len(strat_keys))

        stages = [
            ("embed_ms", "Embed", "#94a3b8"),
            ("search_ms", "Vector Search", "#64748b"),
            ("rerank_ms", "Rerank", "#475569"),
            ("kv_load_ms", "KV Load/RoPE", "#0ea5e9"),
            ("select_ms", "Token Select", "#f59e0b"),
            ("prefill_ms", "Prefill Compute", "#2563eb"),
            ("decode_ms", "Decode", "#10b981"),
        ]

        fig, ax = plt.subplots(figsize=(10.5, 5.5))
        bottom = np.zeros(len(strat_keys), dtype=np.float64)
        for key, label, color in stages:
            vals = np.array(
                [strats_dict[s]["mean_timings"].get(key, 0.0) for s in strat_keys],
                dtype=np.float64,
            )
            ax.bar(x, vals, bottom=bottom, label=label, color=color, width=0.58)
            bottom += vals

        ax.set_xticks(x)
        ax.set_xticklabels([_LABELS.get(s, s) for s in strat_keys], rotation=18, ha="right")
        ax.set_ylabel("Latency (ms)")
        ax.set_title("RAG End-to-End Stage Latency Breakdown (Retrieval vs Prefill vs Decode)")
        ax.legend(loc="upper right", ncol=2, frameon=True, fontsize=8.5)
        fig.tight_layout()
        p1 = out_dir / "stage_latency_breakdown.png"
        fig.savefig(p1, dpi=160)
        plt.close(fig)
        generated.append(p1)

    # 2. TTFT Scaling Curve
    if "scaling" in results and results["scaling"].get("series"):
        scaling = results["scaling"]
        series = scaling["series"]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 5.0))

        for s_key, rows in series.items():
            if not rows:
                continue
            xs = [r["actual_tokens"] for r in rows]
            ys = [r["ttft_ms"] for r in rows]
            sp = [r["speedup_vs_full"] for r in rows]
            color = _COLORS.get(s_key, "#334155")
            label = _LABELS.get(s_key, s_key)
            ax1.plot(xs, ys, marker="o", linewidth=2, color=color, label=label)
            ax2.plot(xs, sp, marker="s", linewidth=2, color=color, label=label)

        ax1.set_xlabel("Input Context Length (tokens)")
        ax1.set_ylabel("Time to First Token (ms)")
        ax1.set_title("TTFT vs Context Length")
        ax1.legend(fontsize=8, loc="upper left")

        ax2.set_xlabel("Input Context Length (tokens)")
        ax2.set_ylabel("TTFT Speedup vs Full Prefill (x)")
        ax2.set_title("Prefill Speedup Scaling")
        ax2.axhline(1.0, color="#94a3b8", linestyle="--", linewidth=1)
        ax2.legend(fontsize=8, loc="upper left")

        # Annotate KV cache memory footprint on ax1
        if scaling.get("actual_tokens") and scaling.get("kv_memory_mb"):
            last_x = scaling["actual_tokens"][-1]
            last_mb = scaling["kv_memory_mb"][-1]
            ax1.annotate(
                f"KV cache @ {last_x} tok:\n{last_mb:.0f} MB",
                xy=(0.97, 0.08),
                xycoords="axes fraction",
                ha="right",
                va="bottom",
                fontsize=8.5,
                bbox=dict(boxstyle="round,pad=0.3", fc="#f8fafc", ec="#cbd5e1"),
            )

        fig.tight_layout()
        p2 = out_dir / "ttft_scaling_curve.png"
        fig.savefig(p2, dpi=160)
        plt.close(fig)
        generated.append(p2)

    # 3. Per-Layer KV Drift
    if "layer_drift" in results and results["layer_drift"].get("methods"):
        methods = results["layer_drift"]["methods"]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 5.0))

        for m_key, m_data in methods.items():
            layers = m_data.get("layers", [])
            if not layers:
                continue
            xs = [item["layer_idx"] for item in layers]
            v_rel = [item["v_rel_l2"] for item in layers]
            v_cos = [item["v_cosine"] for item in layers]
            color = _COLORS.get(m_key, "#334155")
            label = _LABELS.get(m_key, m_key)
            ax1.plot(xs, v_rel, marker="o", markersize=3.5, linewidth=1.8, color=color, label=label)
            ax2.plot(xs, v_cos, marker="o", markersize=3.5, linewidth=1.8, color=color, label=label)

        ax1.set_xlabel("Transformer Layer Index")
        ax1.set_ylabel("Relative Value L2 Drift")
        ax1.set_title("Per-Layer Value Tensor Drift vs Full Prefill")
        ax1.legend(fontsize=8, loc="upper left")

        ax2.set_xlabel("Transformer Layer Index")
        ax2.set_ylabel("Mean Value Cosine Similarity")
        ax2.set_title("Per-Layer Value Cosine Similarity vs Oracle")
        ax2.legend(fontsize=8, loc="lower left")

        fig.tight_layout()
        p3 = out_dir / "layer_kv_drift.png"
        fig.savefig(p3, dpi=160)
        plt.close(fig)
        generated.append(p3)

    # 4. Speed vs Quality Pareto Frontier
    if "pareto" in results and results["pareto"].get("points"):
        points = results["pareto"]["points"]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 5.0))

        by_strat: dict[str, list[dict[str, Any]]] = {}
        for pt in points:
            by_strat.setdefault(pt["strategy"], []).append(pt)

        for s_key, pts in by_strat.items():
            pts_sorted = sorted(pts, key=lambda p: p["ratio"])
            xs = [p["speedup_vs_full"] for p in pts_sorted]
            f1s = [p["f1"] for p in pts_sorted]
            top1s = [p["top1_match"] for p in pts_sorted]
            color = _COLORS.get(s_key, "#334155")
            label = _LABELS.get(s_key, s_key)

            ax1.plot(xs, f1s, marker="o", linewidth=2, color=color, label=label)
            ax2.plot(xs, top1s, marker="s", linewidth=2, color=color, label=label)
            for p in pts_sorted:
                ax1.annotate(
                    f"{int(round(p['ratio'] * 100))}%",
                    (p["speedup_vs_full"], p["f1"]),
                    textcoords="offset points",
                    xytext=(4, 4),
                    fontsize=7.5,
                )

        ax1.set_xlabel("TTFT Speedup vs Full Prefill (x)")
        ax1.set_ylabel("Token F1 Score")
        ax1.set_title("Speed vs QA F1 Across Recompute Ratios")
        ax1.legend(fontsize=8.5, loc="lower left")

        ax2.set_xlabel("TTFT Speedup vs Full Prefill (x)")
        ax2.set_ylabel("First-Token Greedy Agreement vs Oracle")
        ax2.set_title("Speed vs Next-Token Logit Agreement")
        ax2.legend(fontsize=8.5, loc="lower left")

        fig.tight_layout()
        p4 = out_dir / "pareto_speed_quality.png"
        fig.savefig(p4, dpi=160)
        plt.close(fig)
        generated.append(p4)

    return generated


def write_markdown_report(
    results: dict[str, Any],
    output_dir: Path,
    plot_paths: list[Path] | None = None,
) -> Path:
    """Write a comprehensive Markdown benchmark report to <output_dir>/report.md."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = results.get("meta", {})

    lines: list[str] = [
        "# RAG Prefill & Non-Prefix KV Cache Reuse Benchmark Report",
        "",
        f"- **Model**: `{meta.get('model_id', 'unknown')}`",
        f"- **Auxiliary Model (CacheClip)**: `{meta.get('aux_model_id', 'unknown')}`",
        f"- **Recompute Ratio**: `{meta.get('recompute_ratio', 0.15):.2f}`",
        (
            f"- **Geometry**: `{meta.get('num_layers', '?')} layers`, "
            f"`{meta.get('num_kv_heads', '?')} KV heads`, "
            f"`head_dim={meta.get('head_dim', '?')}`"
        ),
        f"- **Generated (UTC)**: `{meta.get('timestamp', '')}`",
        "",
    ]

    if "multihop" in results:
        mh = results["multihop"]
        lines.extend(
            [
                "## 1. End-to-End Multi-Hop RAG Latency & Quality",
                "",
                "| Strategy | Embed (ms) | Search (ms) | Rerank (ms) | KV Load (ms) | Select (ms) | Prefill (ms) | TTFT (ms) | Speedup | Contains | F1 | Top-1 Agree |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for s_key, s_data in mh.get("strategies", {}).items():
            mt = s_data["mean_timings"]
            lines.append(
                f"| `{s_key}` | {mt['embed_ms']:.1f} | {mt['search_ms']:.1f} | {mt['rerank_ms']:.1f} | "
                f"{mt['kv_load_ms']:.1f} | {mt['select_ms']:.1f} | {mt['prefill_ms']:.1f} | "
                f"{s_data['mean_ttft_ms']:.1f} | {s_data['speedup_vs_full']:.2f}x | "
                f"{s_data['contains']:.2f} | {s_data['f1']:.2f} | {s_data['top1_match']:.2f} |"
            )
        tier = mh.get("storage_tier_comparison", {})
        lines.extend(
            [
                "",
                (
                    f"- **Two-tier Chunk KV Load**: RAM hit `{tier.get('ram_hit_kv_load_ms', 0.0):.2f} ms` "
                    f"vs Cold-RAM Disk `.safetensors` hit `{tier.get('disk_hit_kv_load_ms', 0.0):.2f} ms`."
                ),
                "",
            ]
        )

    if "prefix_thrash" in results:
        pt = results["prefix_thrash"]
        lines.extend(
            [
                "## 2. Reordered-Chunk Prefix-Thrash Test",
                "",
                "| Query Ordering | Prefix Cache Hit | Prefix TTFT (ms) | CacheBlend Reuse | CacheBlend TTFT (ms) |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for c in pt.get("cases", []):
            pc = c["strategies"].get("prefix_cache", {})
            cb = c["strategies"].get("cache_blend", {})
            lines.append(
                f"| {c['label']} | {pc.get('prefix_hit_ratio', 0.0) * 100:.1f}% | "
                f"{pc.get('ttft_ms', 0.0):.1f} | {cb.get('chunk_reuse_ratio', 0.0) * 100:.1f}% | "
                f"{cb.get('ttft_ms', 0.0):.1f} |"
            )
        lines.append("")

    if "scaling" in results:
        sc = results["scaling"]
        lines.extend(
            [
                "## 3. Context-Length Scaling & 2-Hop NIAH",
                "",
                "| Strategy | Tokens | KV Cache (MB) | TTFT (ms) | Speedup | Contains |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for s_key, rows in sc.get("series", {}).items():
            for row in rows:
                lines.append(
                    f"| `{s_key}` | {row['actual_tokens']} | {row['kv_memory_mb']:.1f} | "
                    f"{row['ttft_ms']:.1f} | {row['speedup_vs_full']:.2f}x | {row['contains']:.2f} |"
                )
        lines.append("")

    if "layer_drift" in results:
        ld = results["layer_drift"]
        lines.extend(
            [
                "## 4. Per-Layer KV Cache Drift vs Full Prefill",
                "",
                "| Method | Mean K Rel-L2 | Mean V Rel-L2 | Mean K Cosine | Mean V Cosine | Selected Tokens |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for m_key, m_data in ld.get("methods", {}).items():
            lines.append(
                f"| `{m_key}` | {m_data['mean_k_rel_l2']:.4f} | {m_data['mean_v_rel_l2']:.4f} | "
                f"{m_data['mean_k_cosine']:.4f} | {m_data['mean_v_cosine']:.4f} | {m_data['selected_count']} |"
            )
        ov = ld.get("selection_overlap", {})
        lines.extend(
            [
                "",
                (
                    f"- **Selection Jaccard (`cache_blend` vs `cache_clip`)**: "
                    f"`{ov.get('cache_blend_vs_cache_clip_jaccard', 0.0):.3f}`"
                ),
                "",
            ]
        )

    if plot_paths:
        lines.append("## 5. Visualizations")
        lines.append("")
        for p in plot_paths:
            rel = p.relative_to(out_dir) if p.is_relative_to(out_dir) else p.name
            lines.append(f"![{p.stem}]({rel})")
            lines.append("")

    report_path = out_dir / "report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def print_rich_summary(results: dict[str, Any], console: Console | None = None) -> None:
    """Render concise Rich tables summarizing benchmark findings."""
    con = console or Console()

    if "multihop" in results:
        table = Table(title="Multi-Hop RAG: Retrieval vs Prefill Latency & Quality")
        table.add_column("Strategy", style="cyan")
        table.add_column("Retrieval (ms)", justify="right")
        table.add_column("KV Load (ms)", justify="right")
        table.add_column("Select (ms)", justify="right")
        table.add_column("Prefill (ms)", justify="right")
        table.add_column("TTFT (ms)", justify="right", style="bold")
        table.add_column("Speedup", justify="right", style="green")
        table.add_column("Contains", justify="right")
        table.add_column("F1", justify="right")
        table.add_column("Top-1", justify="right")

        for s_key, s_data in results["multihop"].get("strategies", {}).items():
            mt = s_data["mean_timings"]
            ret_ms = mt["embed_ms"] + mt["search_ms"] + mt["rerank_ms"]
            table.add_row(
                s_key,
                f"{ret_ms:.1f}",
                f"{mt['kv_load_ms']:.1f}",
                f"{mt['select_ms']:.1f}",
                f"{mt['prefill_ms']:.1f}",
                f"{s_data['mean_ttft_ms']:.1f}",
                f"{s_data['speedup_vs_full']:.2f}x",
                f"{s_data['contains']:.2f}",
                f"{s_data['f1']:.2f}",
                f"{s_data['top1_match']:.2f}",
            )
        con.print(table)

    if "prefix_thrash" in results:
        table = Table(title="Prefix-Thrash: Chained Block Hash vs Chunk KV Reuse")
        table.add_column("Ordering", style="cyan")
        table.add_column("Prefix Hit %", justify="right")
        table.add_column("Prefix TTFT (ms)", justify="right")
        table.add_column("CacheBlend Reuse %", justify="right")
        table.add_column("CacheBlend TTFT (ms)", justify="right")

        for c in results["prefix_thrash"].get("cases", []):
            pc = c["strategies"].get("prefix_cache", {})
            cb = c["strategies"].get("cache_blend", {})
            table.add_row(
                c["label"],
                f"{pc.get('prefix_hit_ratio', 0.0) * 100:.1f}%",
                f"{pc.get('ttft_ms', 0.0):.1f}",
                f"{cb.get('chunk_reuse_ratio', 0.0) * 100:.1f}%",
                f"{cb.get('ttft_ms', 0.0):.1f}",
            )
        con.print(table)

    if "layer_drift" in results:
        table = Table(title="Layer-Wise KV Drift vs Full Prefill Oracle")
        table.add_column("Method", style="cyan")
        table.add_column("K Rel-L2", justify="right")
        table.add_column("V Rel-L2", justify="right")
        table.add_column("K Cosine", justify="right")
        table.add_column("V Cosine", justify="right")
        for m_key, m_data in results["layer_drift"].get("methods", {}).items():
            table.add_row(
                m_key,
                f"{m_data['mean_k_rel_l2']:.4f}",
                f"{m_data['mean_v_rel_l2']:.4f}",
                f"{m_data['mean_k_cosine']:.4f}",
                f"{m_data['mean_v_cosine']:.4f}",
            )
        con.print(table)
