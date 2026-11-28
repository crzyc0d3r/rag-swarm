"""Typer CLI for rag-kv: ingest, query, benchmark, cache-stats, and cache-clear."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from rag_kv.benchmarks import ALL_STRATEGIES, BenchmarkSuiteRunner
from rag_kv.config import EngineConfig, RetrievalConfig, Strategy
from rag_kv.kv_store import ChunkKVStore
from rag_kv.model_adapter import MLXModelAdapter
from rag_kv.pipeline import RagPipeline
from rag_kv.reporting import generate_plots, print_rich_summary, write_markdown_report

app = typer.Typer(
    name="rag-kv",
    help="Non-prefix KV cache reuse and prefill optimization for RAG on Apple MLX.",
    add_completion=False,
)
console = Console()


@app.command()
def ingest(
    docs_dir: Path = typer.Argument(..., exists=True, file_okay=False, help="Folder of .txt/.md files."),
    model: str = typer.Option("mlx-community/Qwen2.5-7B-Instruct-4bit", "--model", help="Target MLX model ID."),
    cache_dir: Path = typer.Option(Path(".rag_kv_cache"), "--cache-dir", help="Disk directory for chunk KV caches."),
    prewarm: bool = typer.Option(True, "--prewarm/--no-prewarm", help="Precompute and persist chunk KV caches."),
) -> None:
    """Ingest a folder of .txt/.md documents and prewarm persistent chunk KV caches."""
    adapter = MLXModelAdapter.from_pretrained(model)
    e_cfg = EngineConfig(model_id=model, kv_disk_dir=cache_dir)
    r_cfg = RetrievalConfig(use_reranker=False)
    pipeline = RagPipeline(adapter=adapter, engine_config=e_cfg, retrieval_config=r_cfg)

    stats = pipeline.ingest_directory(docs_dir, prewarm_kv=prewarm)
    kv_stats = pipeline.kv_store.stats()

    console.print(
        f"[bold green]Ingested[/bold green] {stats['num_docs']} docs -> "
        f"{stats['num_chunks']} chunks | embed={stats['embed_ms']:.1f} ms | "
        f"prewarm={stats['prewarm_ms']:.1f} ms"
    )
    console.print(
        f"Disk KV entries: {kv_stats['disk_entries']} "
        f"({kv_stats['disk_bytes'] / (1024 * 1024):.2f} MB) in [cyan]{cache_dir}[/cyan]"
    )


@app.command()
def query(
    question: str = typer.Argument(..., help="Question to answer over the document corpus."),
    docs: Path = typer.Option(Path("examples/sample_docs"), "--docs", exists=True, file_okay=False, help="Folder of .txt/.md files."),
    strategy: str = typer.Option("cache_blend", "--strategy", help="Strategy name or 'all'."),
    recompute_ratio: float = typer.Option(0.15, "--recompute-ratio", help="Fraction of chunks[1:] tokens to selectively recompute."),
    model: str = typer.Option("mlx-community/Qwen2.5-7B-Instruct-4bit", "--model", help="Target MLX model ID."),
    aux_model: str = typer.Option("mlx-community/Qwen2.5-0.5B-Instruct-4bit", "--aux-model", help="Auxiliary MLX model ID for CacheClip."),
    cache_dir: Path = typer.Option(Path(".rag_kv_cache"), "--cache-dir", help="Disk directory for chunk KV caches."),
    rerank: bool = typer.Option(True, "--rerank/--no-rerank", help="Enable cross-encoder reranking."),
    max_new_tokens: int = typer.Option(64, "--max-new-tokens", help="Maximum generated tokens."),
) -> None:
    """Retrieve chunks, execute KV-cached prefill + decode, and display stage timings."""
    adapter = MLXModelAdapter.from_pretrained(model)
    e_cfg = EngineConfig(
        model_id=model,
        aux_model_id=aux_model,
        recompute_ratio=recompute_ratio,
        kv_disk_dir=cache_dir,
        max_new_tokens=max_new_tokens,
    )
    r_cfg = RetrievalConfig(use_reranker=rerank)
    pipeline = RagPipeline(adapter=adapter, engine_config=e_cfg, retrieval_config=r_cfg)

    # Index docs (does not recompute chunk KVs if already persisted in cache_dir)
    pipeline.ingest_directory(docs, prewarm_kv=False)
    if hasattr(pipeline.retriever.embedder, "warmup"):
        pipeline.retriever.embedder.warmup()
    if pipeline.retriever.reranker is not None and hasattr(
        pipeline.retriever.reranker, "warmup"
    ):
        pipeline.retriever.reranker.warmup()

    if strategy.lower() == "all":
        strats = ALL_STRATEGIES
    else:
        strats = [Strategy(strategy)]

    retrieved, emb_ms, srch_ms, rr_ms = pipeline.retriever.retrieve(
        question,
        top_k_retrieve=r_cfg.top_k_retrieve,
        top_k_final=r_cfg.top_k_final,
        use_reranker=r_cfg.use_reranker,
    )
    prompt = pipeline.assembler.assemble([rc.chunk for rc in retrieved], question)

    table = Table(title=f"RAG Query ({prompt.total_tokens} input tokens)")
    table.add_column("Strategy", style="cyan")
    table.add_column("Retrieval (ms)", justify="right")
    table.add_column("KV Load (ms)", justify="right")
    table.add_column("Select (ms)", justify="right")
    table.add_column("Prefill (ms)", justify="right")
    table.add_column("TTFT (ms)", justify="right", style="bold")
    table.add_column("Decode (ms)", justify="right")
    table.add_column("Recomp %", justify="right")
    table.add_column("Answer")

    for strat in strats:
        gen_res, _ = pipeline.engine.generate(prompt, strategy=strat, recompute_ratio=recompute_ratio)
        ret_ms = emb_ms + srch_ms + rr_ms
        ttft = ret_ms + gen_res.timings.ttft_ms
        table.add_row(
            strat.value,
            f"{ret_ms:.1f}",
            f"{gen_res.timings.kv_load_ms:.1f}",
            f"{gen_res.timings.select_ms:.1f}",
            f"{gen_res.timings.prefill_ms:.1f}",
            f"{ttft:.1f}",
            f"{gen_res.timings.decode_ms:.1f}",
            f"{gen_res.recompute_ratio_actual * 100:.1f}%",
            gen_res.answer_text.replace("\n", " ")[:100],
        )

    console.print(table)


@app.command()
def benchmark(
    suite: str = typer.Option("all", "--suite", help="all, multihop, prefix_thrash, scaling, drift, or pareto."),
    model: str = typer.Option("mlx-community/Qwen2.5-7B-Instruct-4bit", "--model", help="Target MLX model ID."),
    aux_model: str = typer.Option("mlx-community/Qwen2.5-0.5B-Instruct-4bit", "--aux-model", help="Auxiliary MLX model ID for CacheClip."),
    recompute_ratio: float = typer.Option(0.15, "--recompute-ratio", help="Selective recompute ratio."),
    scaling_lengths: str = typer.Option("2048,4096,8192", "--scaling-lengths", help="Comma-separated context lengths."),
    output_dir: Path = typer.Option(Path("reports/latest"), "--output-dir", help="Directory for results.json, report.md, and plots."),
    cache_dir: Path = typer.Option(Path(".rag_kv_cache"), "--cache-dir", help="Scratch cache directory for benchmarks."),
    rerank: bool = typer.Option(True, "--rerank/--no-rerank", help="Enable cross-encoder reranking."),
    quick: bool = typer.Option(False, "--quick", help="Run reduced benchmark counts for faster iteration."),
) -> None:
    """Run the full prefill vs retrieval benchmark suite, write JSON/MD reports, and generate plots."""
    lengths = [int(x.strip()) for x in scaling_lengths.split(",") if x.strip()]
    adapter = MLXModelAdapter.from_pretrained(model)
    e_cfg = EngineConfig(
        model_id=model,
        aux_model_id=aux_model,
        recompute_ratio=recompute_ratio,
        kv_disk_dir=cache_dir,
    )
    r_cfg = RetrievalConfig(use_reranker=rerank)

    runner = BenchmarkSuiteRunner(
        adapter=adapter,
        engine_config=e_cfg,
        retrieval_config=r_cfg,
    )
    suites = [s.strip() for s in suite.split(",") if s.strip()]
    results = runner.run_all(
        suites=suites,
        scaling_lengths=lengths,
        recompute_ratio=recompute_ratio,
        output_dir=output_dir,
        quick=quick,
    )

    plot_paths = generate_plots(results, output_dir / "plots")
    report_path = write_markdown_report(results, output_dir, plot_paths=plot_paths)
    print_rich_summary(results, console=console)
    console.print(f"\n[bold green]Report written to[/bold green] [cyan]{report_path}[/cyan]")
    console.print(f"[bold green]JSON written to[/bold green] [cyan]{output_dir / 'results.json'}[/cyan]")


@app.command("cache-stats")
def cache_stats(
    cache_dir: Path = typer.Option(Path(".rag_kv_cache"), "--cache-dir", help="Disk directory for chunk KV caches."),
) -> None:
    """Inspect on-disk safetensors chunk KV cache occupancy."""
    store = ChunkKVStore(disk_dir=cache_dir)
    stats = store.stats()
    table = Table(title=f"KV Cache Stats ({cache_dir})")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right")
    for k, v in stats.items():
        if "bytes" in k:
            table.add_row(k, f"{v:,} ({v / (1024 * 1024):.2f} MB)")
        else:
            table.add_row(k, str(v))
    console.print(table)


@app.command("cache-clear")
def cache_clear(
    cache_dir: Path = typer.Option(Path(".rag_kv_cache"), "--cache-dir", help="Disk directory for chunk KV caches."),
    yes: Optional[bool] = typer.Option(True, "--yes/--no", help="Confirm deletion of cached .safetensors files."),
) -> None:
    """Delete persisted chunk KV cache files in --cache-dir."""
    if not yes:
        console.print("Aborted.")
        raise typer.Exit(code=0)
    store = ChunkKVStore(disk_dir=cache_dir)
    store.clear_all()
    console.print(f"[bold green]Cleared[/bold green] chunk KV caches in [cyan]{cache_dir}[/cyan].")


if __name__ == "__main__":
    app()
