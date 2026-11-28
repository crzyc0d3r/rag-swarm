"""Benchmark suite runner for RAG prefill vs retrieval, prefix thrash, scaling, drift, and Pareto."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rag_kv.config import EngineConfig, RetrievalConfig, Strategy
from rag_kv.datasets import (
    build_multihop_qa_dataset,
    build_niah_scaling_dataset,
    build_prefix_thrash_dataset,
)
from rag_kv.kv_store import ChunkKVStore, PagedPrefixCache, kv_memory_bytes
from rag_kv.metrics import (
    compute_layer_kv_drift,
    compute_logit_metrics,
    contains_answer,
    exact_match,
    rouge_l,
    selection_jaccard,
    sequence_token_agreement,
    token_f1,
)
from rag_kv.model_adapter import MLXModelAdapter, clear_mlx_memory
from rag_kv.pipeline import PromptAssembler, RagPipeline
from rag_kv.retrieval import RagRetriever
from rag_kv.strategies import SelectivePrefillEngine
from rag_kv.types import AssembledPrompt

ALL_STRATEGIES: list[Strategy] = [
    Strategy.FULL_PREFILL,
    Strategy.PREFIX_CACHE,
    Strategy.NAIVE_SPLICE,
    Strategy.EPIC,
    Strategy.CACHE_BLEND,
    Strategy.CACHE_CLIP,
]


def _mean(vals: list[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


class BenchmarkSuiteRunner:
    """Orchestrates reproducible latency, KV-drift, and quality benchmarks."""

    def __init__(
        self,
        adapter: MLXModelAdapter,
        engine_config: EngineConfig,
        retrieval_config: RetrievalConfig | None = None,
        retriever: RagRetriever | None = None,
        aux_adapter: MLXModelAdapter | None = None,
    ) -> None:
        self.adapter = adapter
        self.engine_config = engine_config
        self.retrieval_config = retrieval_config or RetrievalConfig()
        self.retriever = retriever
        self.aux_adapter = aux_adapter
        self.assembler = PromptAssembler(adapter.tokenizer, engine_config.system_prompt)
        self._warmed_up = False
        self._aux_warmed_up = False

    def _new_engine(self, cache_subdir: Path) -> tuple[ChunkKVStore, SelectivePrefillEngine]:
        store = ChunkKVStore(
            ram_budget_bytes=self.engine_config.kv_ram_budget_bytes,
            disk_dir=cache_subdir,
        )
        prefix_cache = PagedPrefixCache(
            block_size=self.engine_config.prefix_block_size,
            max_blocks=self.engine_config.prefix_max_blocks,
        )
        engine = SelectivePrefillEngine(
            adapter=self.adapter,
            config=self.engine_config,
            kv_store=store,
            prefix_cache=prefix_cache,
            aux_adapter=self.aux_adapter,
        )
        return store, engine

    def _warmup(self, strategies: list[Strategy]) -> None:
        if not self._warmed_up:
            store, engine = self._new_engine(self.engine_config.kv_disk_dir / "_warmup")
            tiny_chunks = []
            from rag_kv.types import Chunk

            for i in range(2):
                txt = f"Warmup passage {i}: Cluster node alpha uses port 800{i}."
                tiny_chunks.append(
                    Chunk(
                        chunk_id=f"w{i}",
                        doc_id="w",
                        text=txt,
                        chunk_hash=f"w_hash_{i}",
                        chunk_index=i,
                    )
                )
            prompt = self.assembler.assemble(tiny_chunks, "Which port does alpha use?")
            for strat in (Strategy.FULL_PREFILL, Strategy.NAIVE_SPLICE, Strategy.CACHE_BLEND):
                engine.generate(prompt, strategy=strat, max_new_tokens=4)
            store.clear_all()
            clear_mlx_memory()
            self._warmed_up = True

        if Strategy.CACHE_CLIP in strategies and not self._aux_warmed_up:
            store, engine = self._new_engine(self.engine_config.kv_disk_dir / "_warmup_aux")
            aux = engine.get_aux_adapter()
            self.aux_adapter = aux
            aux.last_layer_token_importance(
                list(range(1, 33)), query_start=24, chunk_spans=[(8, 16), (16, 24)]
            )
            clear_mlx_memory()
            self._aux_warmed_up = True

    def run_multihop_benchmark(
        self,
        strategies: list[Strategy] | None = None,
        recompute_ratio: float | None = None,
        max_cases: int | None = None,
    ) -> dict[str, Any]:
        """Run end-to-end RAG retrieval + 6-strategy prefill/decode on Multi-Hop QA."""
        strats = strategies or ALL_STRATEGIES
        r = self.engine_config.recompute_ratio if recompute_ratio is None else recompute_ratio
        self._warmup(strats)

        docs, cases = build_multihop_qa_dataset()
        if max_cases is not None:
            cases = cases[:max_cases]

        cache_dir = self.engine_config.kv_disk_dir / "bench_multihop"
        store, engine = self._new_engine(cache_dir)
        store.clear_all()

        pipeline = RagPipeline(
            adapter=self.adapter,
            engine_config=self.engine_config.model_copy(
                update={"recompute_ratio": r, "kv_disk_dir": cache_dir}
            ),
            retrieval_config=self.retrieval_config,
            retriever=self.retriever,
            kv_store=store,
            engine=engine,
        )
        ingest_info = pipeline.ingest_documents(docs, prewarm_kv=True)
        if hasattr(pipeline.retriever.embedder, "warmup"):
            pipeline.retriever.embedder.warmup()
        if pipeline.retriever.reranker is not None and hasattr(
            pipeline.retriever.reranker, "warmup"
        ):
            pipeline.retriever.reranker.warmup()

        # Pre-retrieve once per case so retrieval timing is measured identically and
        # all strategies evaluate over the exact same retrieved context.
        retrieved_prompts: list[tuple[Any, AssembledPrompt, float, float, float]] = []
        for case in cases:
            ret_chunks, emb_ms, srch_ms, rr_ms = pipeline.retriever.retrieve(
                case.question,
                top_k_retrieve=self.retrieval_config.top_k_retrieve,
                top_k_final=self.retrieval_config.top_k_final,
                use_reranker=self.retrieval_config.use_reranker,
            )
            prompt = self.assembler.assemble([rc.chunk for rc in ret_chunks], case.question)
            retrieved_prompts.append((case, prompt, emb_ms, srch_ms, rr_ms))

        # Measure RAM vs Disk kv_load_ms on the first prompt
        sample_prompt = retrieved_prompts[0][1]
        _, _, ram_load_ms, _ = engine.assemble_spliced_kv(sample_prompt, shared_prefix=True)
        store.clear_ram()
        _, _, disk_load_ms, _ = engine.assemble_spliced_kv(sample_prompt, shared_prefix=True)
        clear_mlx_memory()

        oracle_outputs: dict[str, dict[str, Any]] = {}
        strat_results: dict[str, Any] = {}

        # Ensure full_prefill runs first to establish oracle baselines
        ordered_strats = [Strategy.FULL_PREFILL] + [
            s for s in strats if s != Strategy.FULL_PREFILL
        ]

        for strat in ordered_strats:
            engine.prefix_cache.clear()
            case_records: list[dict[str, Any]] = []
            for case, prompt, emb_ms, srch_ms, rr_ms in retrieved_prompts:
                gen_res, _ = engine.generate(
                    prompt,
                    strategy=strat,
                    recompute_ratio=r,
                    capture_first_logits=True,
                )
                gen_res.timings.embed_ms = emb_ms
                gen_res.timings.search_ms = srch_ms
                gen_res.timings.rerank_ms = rr_ms
                gen_res.timings.ttft_ms = (
                    emb_ms + srch_ms + rr_ms + gen_res.timings.ttft_ms
                )
                gen_res.timings.total_ms = gen_res.timings.ttft_ms + gen_res.timings.decode_ms

                if strat == Strategy.FULL_PREFILL:
                    oracle_outputs[case.case_id] = {
                        "tokens": gen_res.generated_tokens,
                        "logits": gen_res.first_token_logits,
                    }

                ora = oracle_outputs[case.case_id]
                l_metrics = compute_logit_metrics(
                    gen_res.first_token_logits or [], ora["logits"] or []
                )
                tok_agree = sequence_token_agreement(
                    gen_res.generated_tokens, ora["tokens"]
                )

                case_records.append(
                    {
                        "case_id": case.case_id,
                        "question": case.question,
                        "gold_answer": case.gold_answer,
                        "answer_text": gen_res.answer_text,
                        "total_tokens": gen_res.total_input_tokens,
                        "recomputed_tokens": gen_res.recomputed_tokens,
                        "recompute_ratio_actual": gen_res.recompute_ratio_actual,
                        "timings": gen_res.timings.model_dump(),
                        "em": exact_match(gen_res.answer_text, case.gold_answer),
                        "contains": contains_answer(gen_res.answer_text, case.gold_answer),
                        "f1": token_f1(gen_res.answer_text, case.gold_answer),
                        "rouge_l": rouge_l(gen_res.answer_text, case.gold_answer),
                        "token_agreement": tok_agree,
                        **l_metrics,
                    }
                )
                clear_mlx_memory()

            mean_timings = {
                k: _mean([rec["timings"][k] for rec in case_records])
                for k in case_records[0]["timings"]
            }
            strat_results[strat.value] = {
                "mean_timings": mean_timings,
                "mean_ttft_ms": mean_timings["ttft_ms"],
                "mean_prefill_stage_ms": (
                    mean_timings["kv_load_ms"]
                    + mean_timings["select_ms"]
                    + mean_timings["prefill_ms"]
                ),
                "mean_recompute_ratio": _mean(
                    [rec["recompute_ratio_actual"] for rec in case_records]
                ),
                "em": _mean([rec["em"] for rec in case_records]),
                "contains": _mean([rec["contains"] for rec in case_records]),
                "f1": _mean([rec["f1"] for rec in case_records]),
                "rouge_l": _mean([rec["rouge_l"] for rec in case_records]),
                "token_agreement": _mean([rec["token_agreement"] for rec in case_records]),
                "kl_divergence": _mean([rec["kl_divergence"] for rec in case_records]),
                "top1_match": _mean([rec["top1_match"] for rec in case_records]),
                "top5_overlap": _mean([rec["top5_overlap"] for rec in case_records]),
                "cases": case_records,
            }

        full_ttft = strat_results[Strategy.FULL_PREFILL.value]["mean_ttft_ms"]
        for s_val, data in strat_results.items():
            data["speedup_vs_full"] = full_ttft / max(1e-6, data["mean_ttft_ms"])

        # Keep only requested strategies in output if FULL_PREFILL wasn't requested
        filtered_strats = {s.value: strat_results[s.value] for s in strats}
        return {
            "ingest": ingest_info,
            "strategies": filtered_strats,
            "storage_tier_comparison": {
                "ram_hit_kv_load_ms": ram_load_ms,
                "disk_hit_kv_load_ms": disk_load_ms,
            },
        }

    def run_prefix_thrash_benchmark(
        self,
        strategies: list[Strategy] | None = None,
        recompute_ratio: float | None = None,
        max_cases: int | None = None,
    ) -> dict[str, Any]:
        """Measure prefix-cache collapse vs 100% chunk reuse on reordered RAG chunks."""
        strats = strategies or [
            Strategy.FULL_PREFILL,
            Strategy.PREFIX_CACHE,
            Strategy.NAIVE_SPLICE,
            Strategy.EPIC,
            Strategy.CACHE_BLEND,
            Strategy.CACHE_CLIP,
        ]
        r = self.engine_config.recompute_ratio if recompute_ratio is None else recompute_ratio
        self._warmup(strats)

        chunks, cases = build_prefix_thrash_dataset()
        if max_cases is not None:
            cases = cases[:max_cases]

        cache_dir = self.engine_config.kv_disk_dir / "bench_prefix_thrash"
        store, engine = self._new_engine(cache_dir)
        store.clear_all()

        engine.precompute_prefix(self.assembler.prefix_tokens, self.assembler.prefix_hash)
        for ch in chunks:
            engine.precompute_chunk(
                self.assembler.encode_chunk(ch.text),
                ch.chunk_hash,
                self.assembler.prefix_tokens,
                self.assembler.prefix_hash,
                shared_prefix=True,
            )

        prompts = [
            (
                case,
                self.assembler.assemble([chunks[idx] for idx in case.chunk_order], case.question),
            )
            for case in cases
        ]

        per_case: list[dict[str, Any]] = [
            {
                "case_id": case.case_id,
                "label": case.label,
                "total_tokens": prompt.total_tokens,
                "strategies": {},
            }
            for case, prompt in prompts
        ]

        for strat in strats:
            engine.prefix_cache.clear()
            for idx, (case, prompt) in enumerate(prompts):
                gen_res, _ = engine.generate(prompt, strategy=strat, recompute_ratio=r)
                chunk_toks_total = sum(e - s for s, e in prompt.chunk_spans)
                if strat == Strategy.PREFIX_CACHE:
                    matched_chunk_toks = max(
                        0, gen_res.prefix_matched_tokens - len(prompt.prefix_tokens)
                    )
                    reuse_ratio = matched_chunk_toks / max(1, chunk_toks_total)
                elif strat == Strategy.FULL_PREFILL:
                    reuse_ratio = 0.0
                else:
                    reuse_ratio = max(
                        0.0,
                        1.0 - (len(gen_res.selected_indices) / max(1, chunk_toks_total)),
                    )

                per_case[idx]["strategies"][strat.value] = {
                    "matched_tokens": gen_res.prefix_matched_tokens,
                    "prefix_hit_ratio": gen_res.prefix_matched_tokens / max(1, prompt.total_tokens),
                    "chunk_reuse_ratio": reuse_ratio,
                    "ttft_ms": gen_res.timings.ttft_ms,
                    "recomputed_tokens": gen_res.recomputed_tokens,
                    "contains": contains_answer(gen_res.answer_text, case.gold_answer),
                    "f1": token_f1(gen_res.answer_text, case.gold_answer),
                }
                clear_mlx_memory()

        reordered_hits = [
            rec["strategies"][Strategy.PREFIX_CACHE.value]["prefix_hit_ratio"]
            for rec in per_case[2:]
            if Strategy.PREFIX_CACHE.value in rec["strategies"]
        ]
        return {
            "cases": per_case,
            "summary": {
                "prefix_cache_reordered_mean_hit_ratio": _mean(reordered_hits),
                "prefix_cache_cold_vs_matched_ratio": (
                    per_case[1]["strategies"][Strategy.PREFIX_CACHE.value]["prefix_hit_ratio"]
                    if len(per_case) > 1
                    and Strategy.PREFIX_CACHE.value in per_case[1]["strategies"]
                    else 0.0
                ),
            },
        }

    def run_scaling_niah_benchmark(
        self,
        strategies: list[Strategy] | None = None,
        target_lengths: list[int] | None = None,
        recompute_ratio: float | None = None,
    ) -> dict[str, Any]:
        """Benchmark TTFT, KV memory footprint, and 2-hop NIAH quality across context lengths."""
        strats = strategies or ALL_STRATEGIES
        r = self.engine_config.recompute_ratio if recompute_ratio is None else recompute_ratio
        self._warmup(strats)

        scaling_cases = build_niah_scaling_dataset(self.assembler, target_lengths=target_lengths)
        cache_dir = self.engine_config.kv_disk_dir / "bench_scaling"
        store, engine = self._new_engine(cache_dir)
        store.clear_all()

        series: dict[str, list[dict[str, Any]]] = {s.value: [] for s in strats}
        kv_mem_mb_list: list[float] = []

        for sc in scaling_cases:
            prompt = sc.prompt
            # Prewarm chunks for this length
            engine.precompute_prefix(prompt.prefix_tokens, prompt.prefix_hash, persist=False)
            for c_toks, c_hash in zip(prompt.chunk_tokens_list, prompt.chunk_hashes):
                engine.precompute_chunk(
                    c_toks,
                    c_hash,
                    prompt.prefix_tokens,
                    prompt.prefix_hash,
                    shared_prefix=True,
                    persist=False,
                )

            kv_mb = kv_memory_bytes(
                self.adapter.num_layers,
                self.adapter.num_kv_heads,
                self.adapter.head_dim,
                prompt.total_tokens,
                self.adapter.dtype_bytes(),
            ) / (1024.0 * 1024.0)
            kv_mem_mb_list.append(kv_mb)

            full_ttft_len: float | None = None
            run_order = [Strategy.FULL_PREFILL] + [
                s for s in strats if s != Strategy.FULL_PREFILL
            ]
            row_map: dict[str, dict[str, Any]] = {}
            for strat in run_order:
                engine.prefix_cache.clear()
                gen_res, _ = engine.generate(prompt, strategy=strat, recompute_ratio=r)
                if strat == Strategy.FULL_PREFILL:
                    full_ttft_len = gen_res.timings.ttft_ms
                row_map[strat.value] = {
                    "target_length": sc.target_length,
                    "actual_tokens": prompt.total_tokens,
                    "kv_memory_mb": kv_mb,
                    "kv_load_ms": gen_res.timings.kv_load_ms,
                    "select_ms": gen_res.timings.select_ms,
                    "prefill_ms": gen_res.timings.prefill_ms,
                    "ttft_ms": gen_res.timings.ttft_ms,
                    "decode_ms": gen_res.timings.decode_ms,
                    "recomputed_tokens": gen_res.recomputed_tokens,
                    "contains": contains_answer(gen_res.answer_text, sc.gold_answer),
                    "f1": token_f1(gen_res.answer_text, sc.gold_answer),
                    "answer_text": gen_res.answer_text,
                }
                clear_mlx_memory()

            for s in strats:
                item = row_map[s.value]
                item["speedup_vs_full"] = (full_ttft_len or item["ttft_ms"]) / max(
                    1e-6, item["ttft_ms"]
                )
                series[s.value].append(item)

            store.clear_ram()
            clear_mlx_memory()

        return {
            "lengths": [sc.target_length for sc in scaling_cases],
            "actual_tokens": [sc.prompt.total_tokens for sc in scaling_cases],
            "kv_memory_mb": kv_mem_mb_list,
            "series": series,
        }

    def run_layer_drift_benchmark(
        self,
        recompute_ratio: float | None = None,
    ) -> dict[str, Any]:
        """Measure per-layer K/V L2 drift & cosine similarity vs full_prefill oracle."""
        r = self.engine_config.recompute_ratio if recompute_ratio is None else recompute_ratio
        self._warmup([Strategy.CACHE_CLIP, Strategy.CACHE_BLEND])

        chunks, cases = build_prefix_thrash_dataset()
        case = cases[2]  # Reversed order [5,4,3,2,1,0]
        prompt = self.assembler.assemble([chunks[idx] for idx in case.chunk_order], case.question)

        cache_dir = self.engine_config.kv_disk_dir / "bench_drift"
        store, engine = self._new_engine(cache_dir)
        store.clear_all()

        # Oracle pass
        oracle_res = engine.prefill(prompt, strategy=Strategy.FULL_PREFILL, capture_kv=True)
        oracle_kv = oracle_res.captured_kv
        assert oracle_kv is not None

        # Evaluate chunks[1:] + query span (where cross-chunk drift occurs)
        drift_span = (prompt.chunk_spans[1][0], prompt.query_span[1])

        configs: list[tuple[str, Strategy, bool]] = [
            ("naive_splice_no_prefix", Strategy.NAIVE_SPLICE, False),
            ("naive_splice", Strategy.NAIVE_SPLICE, True),
            ("epic", Strategy.EPIC, True),
            ("cache_blend", Strategy.CACHE_BLEND, True),
            ("cache_clip", Strategy.CACHE_CLIP, True),
        ]

        methods_out: dict[str, Any] = {}
        selected_sets: dict[str, list[int]] = {}
        for label, strat, shared_pfx in configs:
            res = engine.prefill(
                prompt,
                strategy=strat,
                recompute_ratio=r,
                shared_prefix=shared_pfx,
                capture_kv=True,
            )
            assert res.captured_kv is not None
            layer_metrics = compute_layer_kv_drift(res.captured_kv, oracle_kv, span=drift_span)
            methods_out[label] = {
                "layers": [m.model_dump() for m in layer_metrics],
                "mean_k_rel_l2": _mean([m.k_rel_l2 for m in layer_metrics]),
                "mean_v_rel_l2": _mean([m.v_rel_l2 for m in layer_metrics]),
                "mean_k_cosine": _mean([m.k_cosine for m in layer_metrics]),
                "mean_v_cosine": _mean([m.v_cosine for m in layer_metrics]),
                "selected_count": len(res.selected_indices),
            }
            selected_sets[label] = res.selected_indices
            clear_mlx_memory()

        return {
            "num_layers": self.adapter.num_layers,
            "recompute_ratio": r,
            "methods": methods_out,
            "selection_overlap": {
                "cache_blend_vs_cache_clip_jaccard": selection_jaccard(
                    selected_sets.get("cache_blend", []),
                    selected_sets.get("cache_clip", []),
                ),
                "cache_blend_vs_epic_jaccard": selection_jaccard(
                    selected_sets.get("cache_blend", []),
                    selected_sets.get("epic", []),
                ),
            },
        }

    def run_pareto_benchmark(
        self,
        ratios: list[float] | None = None,
        max_cases: int | None = None,
    ) -> dict[str, Any]:
        """Sweep recompute_ratio across selective methods to build speed-vs-quality Pareto."""
        ratio_list = ratios or [0.0, 0.05, 0.10, 0.15, 0.20, 0.30]
        selective_strats = [Strategy.EPIC, Strategy.CACHE_BLEND, Strategy.CACHE_CLIP]
        self._warmup(selective_strats)

        docs, cases = build_multihop_qa_dataset()
        cases = cases[: (max_cases or 4)]

        cache_dir = self.engine_config.kv_disk_dir / "bench_pareto"
        store, engine = self._new_engine(cache_dir)
        store.clear_all()

        pipeline = RagPipeline(
            adapter=self.adapter,
            engine_config=self.engine_config.model_copy(update={"kv_disk_dir": cache_dir}),
            retrieval_config=self.retrieval_config,
            retriever=self.retriever,
            kv_store=store,
            engine=engine,
        )
        pipeline.ingest_documents(docs, prewarm_kv=True)

        prompts: list[tuple[Any, AssembledPrompt]] = []
        for case in cases:
            ret_chunks, _, _, _ = pipeline.retriever.retrieve(
                case.question,
                top_k_retrieve=self.retrieval_config.top_k_retrieve,
                top_k_final=self.retrieval_config.top_k_final,
                use_reranker=self.retrieval_config.use_reranker,
            )
            prompts.append((case, self.assembler.assemble([rc.chunk for rc in ret_chunks], case.question)))

        # Oracle baseline
        oracle_ttfts: list[float] = []
        oracle_logits: dict[str, list[float]] = {}
        for case, prompt in prompts:
            gen_res, _ = engine.generate(
                prompt, strategy=Strategy.FULL_PREFILL, capture_first_logits=True
            )
            oracle_ttfts.append(gen_res.timings.ttft_ms)
            oracle_logits[case.case_id] = gen_res.first_token_logits or []
            clear_mlx_memory()
        mean_oracle_ttft = _mean(oracle_ttfts)

        points: list[dict[str, Any]] = []
        for strat in selective_strats:
            for ratio in ratio_list:
                ttfts: list[float] = []
                f1s: list[float] = []
                contains_list: list[float] = []
                top1s: list[float] = []
                kls: list[float] = []
                for case, prompt in prompts:
                    gen_res, _ = engine.generate(
                        prompt,
                        strategy=strat,
                        recompute_ratio=ratio,
                        capture_first_logits=True,
                    )
                    ttfts.append(gen_res.timings.ttft_ms)
                    f1s.append(token_f1(gen_res.answer_text, case.gold_answer))
                    contains_list.append(contains_answer(gen_res.answer_text, case.gold_answer))
                    lm = compute_logit_metrics(
                        gen_res.first_token_logits or [], oracle_logits[case.case_id]
                    )
                    top1s.append(lm["top1_match"])
                    kls.append(lm["kl_divergence"])
                    clear_mlx_memory()

                mean_ttft = _mean(ttfts)
                points.append(
                    {
                        "strategy": strat.value,
                        "ratio": ratio,
                        "ttft_ms": mean_ttft,
                        "speedup_vs_full": mean_oracle_ttft / max(1e-6, mean_ttft),
                        "f1": _mean(f1s),
                        "contains": _mean(contains_list),
                        "top1_match": _mean(top1s),
                        "kl_divergence": _mean(kls),
                    }
                )

        return {
            "ratios": ratio_list,
            "oracle_ttft_ms": mean_oracle_ttft,
            "points": points,
        }

    def run_all(
        self,
        suites: list[str] | None = None,
        scaling_lengths: list[int] | None = None,
        recompute_ratio: float | None = None,
        output_dir: Path | None = None,
        quick: bool = False,
    ) -> dict[str, Any]:
        """Run selected benchmark suites and optionally save results.json."""
        active = set(suites or ["multihop", "prefix_thrash", "scaling", "drift", "pareto"])
        if "all" in active:
            active = {"multihop", "prefix_thrash", "scaling", "drift", "pareto"}

        r = self.engine_config.recompute_ratio if recompute_ratio is None else recompute_ratio
        results: dict[str, Any] = {
            "meta": {
                "model_id": self.adapter.model_id,
                "aux_model_id": self.engine_config.aux_model_id,
                "recompute_ratio": r,
                "num_layers": self.adapter.num_layers,
                "num_kv_heads": self.adapter.num_kv_heads,
                "head_dim": self.adapter.head_dim,
                "dtype_bytes": self.adapter.dtype_bytes(),
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        }

        if "multihop" in active:
            results["multihop"] = self.run_multihop_benchmark(
                recompute_ratio=r,
                max_cases=3 if quick else None,
            )

        if "prefix_thrash" in active:
            results["prefix_thrash"] = self.run_prefix_thrash_benchmark(
                recompute_ratio=r,
                max_cases=4 if quick else None,
            )

        if "scaling" in active:
            lengths = scaling_lengths or ([1024, 2048, 4096] if quick else [2048, 4096, 8192])
            results["scaling"] = self.run_scaling_niah_benchmark(
                target_lengths=lengths,
                recompute_ratio=r,
            )

        if "drift" in active:
            results["layer_drift"] = self.run_layer_drift_benchmark(recompute_ratio=r)

        if "pareto" in active:
            results["pareto"] = self.run_pareto_benchmark(
                ratios=[0.0, 0.15, 0.30] if quick else [0.0, 0.05, 0.10, 0.15, 0.20, 0.30],
                max_cases=2 if quick else 4,
            )

        if output_dir is not None:
            out_dir = Path(output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "results.json").write_text(
                json.dumps(results, indent=2), encoding="utf-8"
            )

        return results
