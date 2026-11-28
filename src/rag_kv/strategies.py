"""Implementation of all 6 KV-cache reuse strategies and the SelectivePrefillEngine."""

from __future__ import annotations

import time

import mlx.core as mx
import numpy as np

from rag_kv.config import EngineConfig, Strategy
from rag_kv.kv_store import ChunkKVEntry, ChunkKVStore, PagedPrefixCache, kv_memory_bytes
from rag_kv.model_adapter import MLXModelAdapter, build_sparse_causal_mask, sync_eval
from rag_kv.types import (
    AssembledPrompt,
    GenerationResult,
    PrefillResult,
    StageTimings,
)


def select_epic_indices(
    chunk_spans: list[tuple[int, int]],
    recompute_ratio: float,
    head_tokens: int | None = None,
    tail_tokens: int = 0,
) -> list[int]:
    """Select chunk-boundary tokens (LegoLink/EPIC) from chunks[1:].

    Chunk 0 is already exact conditioned on the shared system prefix, so boundary
    recomputation focuses on chunks[1:].
    """
    if len(chunk_spans) <= 1:
        return []

    recomp_spans = chunk_spans[1:]
    if head_tokens is not None:
        selected: set[int] = set()
        for start, end in recomp_spans:
            if head_tokens > 0:
                selected.update(range(start, min(end, start + head_tokens)))
            if tail_tokens > 0:
                selected.update(range(max(start, end - tail_tokens), end))
        return sorted(selected)

    total_recomp = sum(end - start for start, end in recomp_spans)
    if total_recomp == 0 or recompute_ratio <= 0.0:
        return []
    if recompute_ratio >= 1.0:
        return [idx for start, end in recomp_spans for idx in range(start, end)]

    budget = max(1, min(total_recomp, round(recompute_ratio * total_recomp)))
    n_chunks = len(recomp_spans)
    base, rem = divmod(budget, n_chunks)

    selected_set: set[int] = set()
    remaining_budget = budget
    for i, (start, end) in enumerate(recomp_spans):
        if remaining_budget <= 0:
            break
        span_len = end - start
        alloc = min(span_len, base + (1 if i < rem else 0), remaining_budget)
        if alloc <= 0:
            continue
        t_alloc = min(tail_tokens, alloc // 2) if tail_tokens > 0 else 0
        h_alloc = alloc - t_alloc
        selected_set.update(range(start, start + h_alloc))
        if t_alloc > 0:
            selected_set.update(range(end - t_alloc, end))
        remaining_budget -= alloc

    # Top up if earlier shorter chunks left unused budget
    if remaining_budget > 0:
        for start, end in recomp_spans:
            for pos in range(start, end):
                if pos not in selected_set:
                    selected_set.add(pos)
                    remaining_budget -= 1
                    if remaining_budget <= 0:
                        break
            if remaining_budget <= 0:
                break

    return sorted(selected_set)


def select_sliding_window_indices(
    scores: mx.array,
    chunk_spans: list[tuple[int, int]],
    recompute_ratio: float,
    window_size: int = 4,
) -> list[int]:
    """Select high-importance sliding windows across chunks[1:] for CacheClip."""
    if len(chunk_spans) <= 1 or recompute_ratio <= 0.0:
        return []

    recomp_spans = chunk_spans[1:]
    total_recomp = sum(end - start for start, end in recomp_spans)
    if total_recomp == 0:
        return []
    if recompute_ratio >= 1.0:
        return [idx for start, end in recomp_spans for idx in range(start, end)]

    budget = max(1, min(total_recomp, round(recompute_ratio * total_recomp)))
    scores_np = np.asarray(scores, dtype=np.float32)

    windows: list[tuple[float, int, int]] = []
    for start, end in recomp_spans:
        for ws in range(start, end, max(1, window_size)):
            we = min(end, ws + window_size)
            mean_score = float(scores_np[ws:we].mean())
            windows.append((mean_score, ws, we))

    windows.sort(key=lambda item: (-item[0], item[1]))

    selected: set[int] = set()
    for _, ws, we in windows:
        if len(selected) >= budget:
            break
        wlen = we - ws
        if len(selected) + wlen <= budget:
            selected.update(range(ws, we))
        else:
            needed = budget - len(selected)
            sub_positions = list(range(ws, we))
            sub_positions.sort(key=lambda p: (-float(scores_np[p]), p))
            selected.update(sub_positions[:needed])
            break

    return sorted(selected)


class SelectivePrefillEngine:
    """Unified MLX engine implementing full, prefix-cached, spliced, and selective prefill."""

    def __init__(
        self,
        adapter: MLXModelAdapter,
        config: EngineConfig,
        kv_store: ChunkKVStore,
        prefix_cache: PagedPrefixCache | None = None,
        aux_adapter: MLXModelAdapter | None = None,
    ) -> None:
        self.adapter = adapter
        self.config = config
        self.kv_store = kv_store
        self.prefix_cache = prefix_cache or PagedPrefixCache(
            block_size=config.prefix_block_size,
            max_blocks=config.prefix_max_blocks,
        )
        self._aux_adapter = aux_adapter

    def get_aux_adapter(self) -> MLXModelAdapter:
        """Lazily load the CacheClip auxiliary model only when needed."""
        if self._aux_adapter is None:
            self._aux_adapter = MLXModelAdapter.from_pretrained(self.config.aux_model_id)
        return self._aux_adapter

    def _entry_nbytes(self, num_tokens: int) -> int:
        return kv_memory_bytes(
            self.adapter.num_layers,
            self.adapter.num_kv_heads,
            self.adapter.head_dim,
            num_tokens,
            self.adapter.dtype_bytes(),
        )

    def precompute_prefix(
        self,
        prefix_tokens: list[int],
        prefix_hash: str,
        persist: bool = True,
    ) -> ChunkKVEntry:
        """Precompute and cache RoPE-indexed KV tensors for the shared system prefix."""
        key = self.kv_store.make_key(
            self.adapter.model_id, prefix_hash, "__system_prefix__", shared_prefix=True
        )
        existing, _ = self.kv_store.get(key)
        if existing is not None:
            return existing

        h = self.adapter.embed(mx.array(prefix_tokens, dtype=mx.int32)[None, :])
        k_layers: list[mx.array] = []
        v_layers: list[mx.array] = []
        for layer_idx in range(self.adapter.num_layers):
            h, k_raw, v = self.adapter.layer_forward_pre_rope(
                layer_idx, h, offset=0, prefix_kv=None
            )
            k_rot = self.adapter.apply_rope_contiguous(layer_idx, k_raw, offset=0)
            k_layers.append(k_rot)
            v_layers.append(v)

        sync_eval(*k_layers, *v_layers)
        entry = ChunkKVEntry(
            key=key,
            num_tokens=len(prefix_tokens),
            has_rope=True,
            k_layers=k_layers,
            v_layers=v_layers,
            nbytes=self._entry_nbytes(len(prefix_tokens)),
        )
        self.kv_store.put(entry, persist=persist)
        return entry

    def precompute_chunk(
        self,
        chunk_tokens: list[int],
        chunk_hash: str,
        prefix_tokens: list[int],
        prefix_hash: str,
        shared_prefix: bool = True,
        persist: bool = True,
    ) -> ChunkKVEntry:
        """Precompute and store canonical pre-RoPE K and V tensors for one chunk."""
        key = self.kv_store.make_key(
            self.adapter.model_id,
            prefix_hash if shared_prefix else "__no_prefix__",
            chunk_hash,
            shared_prefix=shared_prefix,
        )
        existing, _ = self.kv_store.get(key)
        if existing is not None:
            return existing

        prefix_entry: ChunkKVEntry | None = None
        offset = 0
        if shared_prefix and prefix_tokens:
            prefix_entry = self.precompute_prefix(prefix_tokens, prefix_hash, persist=persist)
            offset = len(prefix_tokens)

        h = self.adapter.embed(mx.array(chunk_tokens, dtype=mx.int32)[None, :])
        k_layers: list[mx.array] = []
        v_layers: list[mx.array] = []
        for layer_idx in range(self.adapter.num_layers):
            p_kv = (
                (prefix_entry.k_layers[layer_idx], prefix_entry.v_layers[layer_idx])
                if prefix_entry is not None
                else None
            )
            h, k_raw, v = self.adapter.layer_forward_pre_rope(
                layer_idx, h, offset=offset, prefix_kv=p_kv
            )
            k_layers.append(k_raw)
            v_layers.append(v)

        sync_eval(*k_layers, *v_layers)
        entry = ChunkKVEntry(
            key=key,
            num_tokens=len(chunk_tokens),
            has_rope=False,
            k_layers=k_layers,
            v_layers=v_layers,
            nbytes=self._entry_nbytes(len(chunk_tokens)),
        )
        self.kv_store.put(entry, persist=persist)
        return entry

    def _get_or_compute_prefix(
        self, prefix_tokens: list[int], prefix_hash: str, counts: dict[str, int]
    ) -> ChunkKVEntry:
        key = self.kv_store.make_key(
            self.adapter.model_id, prefix_hash, "__system_prefix__", shared_prefix=True
        )
        entry, src = self.kv_store.get(key)
        counts[src] = counts.get(src, 0) + 1
        if entry is None:
            entry = self.precompute_prefix(prefix_tokens, prefix_hash, persist=True)
        return entry

    def _get_or_compute_chunk(
        self,
        chunk_tokens: list[int],
        chunk_hash: str,
        prefix_tokens: list[int],
        prefix_hash: str,
        shared_prefix: bool,
        counts: dict[str, int],
    ) -> ChunkKVEntry:
        key = self.kv_store.make_key(
            self.adapter.model_id,
            prefix_hash if shared_prefix else "__no_prefix__",
            chunk_hash,
            shared_prefix=shared_prefix,
        )
        entry, src = self.kv_store.get(key)
        counts[src] = counts.get(src, 0) + 1
        if entry is None:
            entry = self.precompute_chunk(
                chunk_tokens,
                chunk_hash,
                prefix_tokens,
                prefix_hash,
                shared_prefix=shared_prefix,
                persist=True,
            )
        return entry

    def assemble_spliced_kv(
        self,
        prompt: AssembledPrompt,
        shared_prefix: bool = True,
    ) -> tuple[list[mx.array], list[mx.array], float, dict[str, int]]:
        """Load prefix + chunk KVs, re-index pre-RoPE keys to target offsets, and pad query."""
        mx.synchronize()
        t0 = time.perf_counter()
        counts: dict[str, int] = {"ram": 0, "disk": 0, "miss": 0}

        prefix_entry: ChunkKVEntry | None = None
        if prompt.prefix_tokens:
            prefix_entry = self._get_or_compute_prefix(
                prompt.prefix_tokens, prompt.prefix_hash, counts
            )

        chunk_entries: list[ChunkKVEntry] = []
        for c_toks, c_hash in zip(prompt.chunk_tokens_list, prompt.chunk_hashes):
            entry = self._get_or_compute_chunk(
                c_toks,
                c_hash,
                prompt.prefix_tokens,
                prompt.prefix_hash,
                shared_prefix=shared_prefix,
                counts=counts,
            )
            chunk_entries.append(entry)

        q_len = prompt.query_span[1] - prompt.query_span[0]
        k_full: list[mx.array] = []
        v_full: list[mx.array] = []
        for layer_idx in range(self.adapter.num_layers):
            k_parts: list[mx.array] = []
            v_parts: list[mx.array] = []
            if prefix_entry is not None:
                k_parts.append(prefix_entry.k_layers[layer_idx])
                v_parts.append(prefix_entry.v_layers[layer_idx])

            for entry, (c_start, _) in zip(chunk_entries, prompt.chunk_spans):
                k_part = entry.k_layers[layer_idx]
                if not entry.has_rope:
                    k_part = self.adapter.apply_rope_contiguous(
                        layer_idx, k_part, offset=c_start
                    )
                k_parts.append(k_part)
                v_parts.append(entry.v_layers[layer_idx])

            if q_len > 0:
                pad_shape = (1, self.adapter.num_kv_heads, q_len, self.adapter.head_dim)
                dtype = k_parts[0].dtype if k_parts else self.adapter.dtype
                k_parts.append(mx.zeros(pad_shape, dtype=dtype))
                v_parts.append(mx.zeros(pad_shape, dtype=dtype))

            k_full.append(mx.concatenate(k_parts, axis=2))
            v_full.append(mx.concatenate(v_parts, axis=2))

        sync_eval(*k_full, *v_full)
        kv_load_ms = (time.perf_counter() - t0) * 1000.0
        return k_full, v_full, kv_load_ms, counts

    def _run_full_prefill(
        self, prompt: AssembledPrompt, capture_kv: bool
    ) -> PrefillResult:
        mx.synchronize()
        t0 = time.perf_counter()
        tokens = mx.array(prompt.full_tokens, dtype=mx.int32)[None, :]
        h = self.adapter.embed(tokens)

        kv_layers: list[tuple[mx.array, mx.array]] = []
        for layer_idx in range(self.adapter.num_layers):
            h, k_raw, v = self.adapter.layer_forward_pre_rope(
                layer_idx, h, offset=0, prefix_kv=None
            )
            k_rot = self.adapter.apply_rope_contiguous(layer_idx, k_raw, offset=0)
            kv_layers.append((k_rot, v))

        first_logits = self.adapter.lm_head_logits(h[:, -1:, :])
        sync_eval(first_logits, *[k for k, _ in kv_layers], *[v for _, v in kv_layers])
        prefill_ms = (time.perf_counter() - t0) * 1000.0

        kv_cache = self.adapter.build_mlx_kv_cache(kv_layers)
        captured = kv_layers if capture_kv else None
        return PrefillResult(
            strategy=Strategy.FULL_PREFILL,
            first_logits=first_logits,
            kv_cache=kv_cache,
            timings=StageTimings(prefill_ms=prefill_ms, ttft_ms=prefill_ms),
            recomputed_tokens=prompt.total_tokens,
            total_tokens=prompt.total_tokens,
            captured_kv=captured,
        )

    def _run_prefix_cache(
        self, prompt: AssembledPrompt, capture_kv: bool
    ) -> PrefillResult:
        mx.synchronize()
        t_load0 = time.perf_counter()
        matched, cached_kv = self.prefix_cache.match_prefix(prompt.full_tokens)
        if cached_kv is not None:
            sync_eval(*[k for k, _ in cached_kv], *[v for _, v in cached_kv])
        kv_load_ms = (time.perf_counter() - t_load0) * 1000.0

        t_pre0 = time.perf_counter()
        suffix_tokens = prompt.full_tokens[matched:]
        h = self.adapter.embed(mx.array(suffix_tokens, dtype=mx.int32)[None, :])

        kv_layers: list[tuple[mx.array, mx.array]] = []
        for layer_idx in range(self.adapter.num_layers):
            p_kv = cached_kv[layer_idx] if cached_kv is not None else None
            h, k_raw, v = self.adapter.layer_forward_pre_rope(
                layer_idx, h, offset=matched, prefix_kv=p_kv
            )
            k_rot = self.adapter.apply_rope_contiguous(layer_idx, k_raw, offset=matched)
            if p_kv is not None:
                k_all = mx.concatenate([p_kv[0], k_rot], axis=2)
                v_all = mx.concatenate([p_kv[1], v], axis=2)
            else:
                k_all, v_all = k_rot, v
            kv_layers.append((k_all, v_all))

        first_logits = self.adapter.lm_head_logits(h[:, -1:, :])
        sync_eval(first_logits, *[k for k, _ in kv_layers], *[v for _, v in kv_layers])
        prefill_ms = (time.perf_counter() - t_pre0) * 1000.0

        self.prefix_cache.insert_prefix(prompt.full_tokens, kv_layers)
        kv_cache = self.adapter.build_mlx_kv_cache(kv_layers)
        captured = kv_layers if capture_kv else None
        recomputed = prompt.total_tokens - matched
        return PrefillResult(
            strategy=Strategy.PREFIX_CACHE,
            first_logits=first_logits,
            kv_cache=kv_cache,
            timings=StageTimings(
                kv_load_ms=kv_load_ms,
                prefill_ms=prefill_ms,
                ttft_ms=kv_load_ms + prefill_ms,
            ),
            recomputed_tokens=recomputed,
            total_tokens=prompt.total_tokens,
            prefix_matched_tokens=matched,
            cache_source_counts={"prefix_blocks_matched": matched // self.prefix_cache.block_size},
            captured_kv=captured,
        )

    def _run_fixed_selective(
        self,
        prompt: AssembledPrompt,
        strategy: Strategy,
        selected_chunk_indices: list[int],
        k_full: list[mx.array],
        v_full: list[mx.array],
        kv_load_ms: float,
        select_ms: float,
        counts: dict[str, int],
        capture_kv: bool,
    ) -> PrefillResult:
        mx.synchronize()
        t0 = time.perf_counter()

        q_start, q_end = prompt.query_span
        query_indices = list(range(q_start, q_end))
        active_list = sorted(set(selected_chunk_indices).union(query_indices))
        active_arr = mx.array(active_list, dtype=mx.int32)
        active_tokens = mx.array([prompt.full_tokens[i] for i in active_list], dtype=mx.int32)[
            None, :
        ]

        h = self.adapter.embed(active_tokens)
        mask = build_sparse_causal_mask(active_arr, prompt.total_tokens)

        kv_layers: list[tuple[mx.array, mx.array]] = []
        for layer_idx in range(self.adapter.num_layers):
            h, k_upd, v_upd = self.adapter.layer_forward_selective(
                layer_idx, h, active_arr, k_full[layer_idx], v_full[layer_idx], mask=mask
            )
            kv_layers.append((k_upd, v_upd))

        q_len = q_end - q_start
        first_logits = self.adapter.lm_head_logits(h[:, -1:, :] if q_len >= 1 else h)
        sync_eval(first_logits, *[k for k, _ in kv_layers], *[v for _, v in kv_layers])
        prefill_ms = (time.perf_counter() - t0) * 1000.0

        kv_cache = self.adapter.build_mlx_kv_cache(kv_layers)
        captured = kv_layers if capture_kv else None
        return PrefillResult(
            strategy=strategy,
            first_logits=first_logits,
            kv_cache=kv_cache,
            timings=StageTimings(
                kv_load_ms=kv_load_ms,
                select_ms=select_ms,
                prefill_ms=prefill_ms,
                ttft_ms=kv_load_ms + select_ms + prefill_ms,
            ),
            recomputed_tokens=len(active_list),
            total_tokens=prompt.total_tokens,
            selected_indices=selected_chunk_indices,
            cache_source_counts=counts,
            captured_kv=captured,
        )

    def _run_cache_blend(
        self,
        prompt: AssembledPrompt,
        recompute_ratio: float,
        shared_prefix: bool,
        capture_kv: bool,
    ) -> PrefillResult:
        k_full, v_full, kv_load_ms, counts = self.assemble_spliced_kv(
            prompt, shared_prefix=shared_prefix
        )

        # If <= 1 chunk or r == 0, only query tokens need computation
        if len(prompt.chunk_spans) <= 1 or recompute_ratio <= 0.0:
            return self._run_fixed_selective(
                prompt,
                Strategy.CACHE_BLEND,
                [],
                k_full,
                v_full,
                kv_load_ms,
                0.0,
                counts,
                capture_kv,
            )

        c1_start = prompt.chunk_spans[1][0]
        q_start, q_end = prompt.query_span
        n_recomp = q_start - c1_start
        if n_recomp <= 0 or recompute_ratio >= 1.0:
            all_recomp = list(range(c1_start, q_start))
            return self._run_fixed_selective(
                prompt,
                Strategy.CACHE_BLEND,
                all_recomp,
                k_full,
                v_full,
                kv_load_ms,
                0.0,
                counts,
                capture_kv,
            )

        mx.synchronize()
        t_pre0 = time.perf_counter()

        # Step 1: Layer 0 on chunks[1:] + query_span
        l0_indices = list(range(c1_start, q_end))
        l0_arr = mx.array(l0_indices, dtype=mx.int32)
        l0_tokens = mx.array(prompt.full_tokens[c1_start:q_end], dtype=mx.int32)[None, :]
        h_0 = self.adapter.embed(l0_tokens)
        mask_0 = build_sparse_causal_mask(l0_arr, prompt.total_tokens)
        h_1, k_upd_0, v_upd_0 = self.adapter.layer_forward_selective(
            0, h_0, l0_arr, k_full[0], v_full[0], mask=mask_0
        )
        kv_layers: list[tuple[mx.array, mx.array]] = [(k_upd_0, v_upd_0)]

        if self.adapter.num_layers == 1:
            first_logits = self.adapter.lm_head_logits(h_1[:, -1:, :])
            sync_eval(first_logits, k_upd_0, v_upd_0)
            prefill_ms = (time.perf_counter() - t_pre0) * 1000.0
            return PrefillResult(
                strategy=Strategy.CACHE_BLEND,
                first_logits=first_logits,
                kv_cache=self.adapter.build_mlx_kv_cache(kv_layers),
                timings=StageTimings(
                    kv_load_ms=kv_load_ms,
                    prefill_ms=prefill_ms,
                    ttft_ms=kv_load_ms + prefill_ms,
                ),
                recomputed_tokens=len(l0_indices),
                total_tokens=prompt.total_tokens,
                selected_indices=list(range(c1_start, q_start)),
                cache_source_counts=counts,
                captured_kv=kv_layers if capture_kv else None,
            )

        # Pause prefill timer to time Layer 1 HKVD selection separately
        sync_eval(h_1)
        prefill_ms_accum = (time.perf_counter() - t_pre0) * 1000.0

        t_sel0 = time.perf_counter()
        k2_target = max(1, min(n_recomp, round(recompute_ratio * n_recomp)))
        if self.config.gradual_filter and self.adapter.num_layers > 2:
            k1_target = min(
                n_recomp,
                max(k2_target, round(min(1.0, 1.5 * recompute_ratio) * n_recomp)),
            )
        else:
            k1_target = k2_target

        v1_new = self.adapter.compute_v_projection(1, h_1[:, :n_recomp, :])
        v1_cached = v_full[1][:, :, c1_start:q_start, :]
        dev1 = mx.sqrt(
            mx.sum((v1_new.astype(mx.float32) - v1_cached.astype(mx.float32)) ** 2, axis=(0, 1, 3))
        )
        top1_local = mx.sort(mx.argsort(-dev1)[:k1_target])
        sync_eval(top1_local)
        select_ms_accum = (time.perf_counter() - t_sel0) * 1000.0

        top1_local_list = [int(x) for x in top1_local.tolist()]
        selected_1_global = [c1_start + i for i in top1_local_list]

        # Step 2: Layer 1 on selected_1 + query
        t_pre1 = time.perf_counter()
        q_local_in_h1 = list(range(n_recomp, len(l0_indices)))
        gather_h1_idx = mx.array(top1_local_list + q_local_in_h1, dtype=mx.int32)
        h_active_1 = h_1[:, gather_h1_idx, :]

        query_indices = list(range(q_start, q_end))
        active_1_list = selected_1_global + query_indices
        active_1_arr = mx.array(active_1_list, dtype=mx.int32)
        mask_1 = build_sparse_causal_mask(active_1_arr, prompt.total_tokens)

        h_2, k_upd_1, v_upd_1 = self.adapter.layer_forward_selective(
            1, h_active_1, active_1_arr, k_full[1], v_full[1], mask=mask_1
        )
        kv_layers.append((k_upd_1, v_upd_1))

        # Optional gradual filtering at Layer 2
        selected_final = selected_1_global
        h_curr = h_2
        active_curr_arr = active_1_arr
        mask_curr = mask_1

        if (
            self.config.gradual_filter
            and self.adapter.num_layers > 2
            and k1_target > k2_target
        ):
            sync_eval(h_2)
            prefill_ms_accum += (time.perf_counter() - t_pre1) * 1000.0

            t_sel1 = time.perf_counter()
            sel1_arr = mx.array(selected_1_global, dtype=mx.int32)
            v2_new = self.adapter.compute_v_projection(2, h_2[:, :k1_target, :])
            v2_cached = v_full[2][:, :, sel1_arr, :]
            dev2 = mx.sqrt(
                mx.sum(
                    (v2_new.astype(mx.float32) - v2_cached.astype(mx.float32)) ** 2,
                    axis=(0, 1, 3),
                )
            )
            top2_in_sel1 = mx.sort(mx.argsort(-dev2)[:k2_target])
            sync_eval(top2_in_sel1)
            select_ms_accum += (time.perf_counter() - t_sel1) * 1000.0

            top2_pos = [int(x) for x in top2_in_sel1.tolist()]
            selected_final = [selected_1_global[i] for i in top2_pos]

            t_pre1 = time.perf_counter()
            q_local_in_h2 = list(range(k1_target, k1_target + len(query_indices)))
            gather_h2_idx = mx.array(top2_pos + q_local_in_h2, dtype=mx.int32)
            h_curr = h_2[:, gather_h2_idx, :]
            active_curr_arr = mx.array(selected_final + query_indices, dtype=mx.int32)
            mask_curr = build_sparse_causal_mask(active_curr_arr, prompt.total_tokens)

        # Step 3: Remaining layers 2 .. L-1
        for layer_idx in range(2, self.adapter.num_layers):
            h_curr, k_upd, v_upd = self.adapter.layer_forward_selective(
                layer_idx,
                h_curr,
                active_curr_arr,
                k_full[layer_idx],
                v_full[layer_idx],
                mask=mask_curr,
            )
            kv_layers.append((k_upd, v_upd))

        first_logits = self.adapter.lm_head_logits(h_curr[:, -1:, :])
        sync_eval(first_logits, *[k for k, _ in kv_layers], *[v for _, v in kv_layers])
        prefill_ms_accum += (time.perf_counter() - t_pre1) * 1000.0

        kv_cache = self.adapter.build_mlx_kv_cache(kv_layers)
        return PrefillResult(
            strategy=Strategy.CACHE_BLEND,
            first_logits=first_logits,
            kv_cache=kv_cache,
            timings=StageTimings(
                kv_load_ms=kv_load_ms,
                select_ms=select_ms_accum,
                prefill_ms=prefill_ms_accum,
                ttft_ms=kv_load_ms + select_ms_accum + prefill_ms_accum,
            ),
            recomputed_tokens=len(selected_final) + len(query_indices),
            total_tokens=prompt.total_tokens,
            selected_indices=selected_final,
            cache_source_counts=counts,
            captured_kv=kv_layers if capture_kv else None,
        )

    def prefill(
        self,
        prompt: AssembledPrompt,
        strategy: Strategy,
        recompute_ratio: float | None = None,
        shared_prefix: bool | None = None,
        capture_kv: bool = False,
    ) -> PrefillResult:
        """Execute one of the 6 KV-cache prefill strategies."""
        r = self.config.recompute_ratio if recompute_ratio is None else recompute_ratio
        use_shared_prefix = (
            self.config.shared_prefix_precompute if shared_prefix is None else shared_prefix
        )

        if strategy == Strategy.FULL_PREFILL:
            return self._run_full_prefill(prompt, capture_kv=capture_kv)

        if strategy == Strategy.PREFIX_CACHE:
            return self._run_prefix_cache(prompt, capture_kv=capture_kv)

        if strategy == Strategy.NAIVE_SPLICE:
            k_full, v_full, kv_load_ms, counts = self.assemble_spliced_kv(
                prompt, shared_prefix=use_shared_prefix
            )
            return self._run_fixed_selective(
                prompt,
                Strategy.NAIVE_SPLICE,
                [],
                k_full,
                v_full,
                kv_load_ms,
                0.0,
                counts,
                capture_kv,
            )

        if strategy == Strategy.EPIC:
            k_full, v_full, kv_load_ms, counts = self.assemble_spliced_kv(
                prompt, shared_prefix=use_shared_prefix
            )
            t_sel = time.perf_counter()
            selected = select_epic_indices(
                prompt.chunk_spans,
                recompute_ratio=r,
                head_tokens=self.config.epic_head_tokens,
                tail_tokens=self.config.epic_tail_tokens,
            )
            select_ms = (time.perf_counter() - t_sel) * 1000.0
            return self._run_fixed_selective(
                prompt,
                Strategy.EPIC,
                selected,
                k_full,
                v_full,
                kv_load_ms,
                select_ms,
                counts,
                capture_kv,
            )

        if strategy == Strategy.CACHE_BLEND:
            return self._run_cache_blend(
                prompt,
                recompute_ratio=r,
                shared_prefix=use_shared_prefix,
                capture_kv=capture_kv,
            )

        if strategy == Strategy.CACHE_CLIP:
            k_full, v_full, kv_load_ms, counts = self.assemble_spliced_kv(
                prompt, shared_prefix=use_shared_prefix
            )
            aux = self.get_aux_adapter()
            mx.synchronize()
            t_sel = time.perf_counter()
            scores = aux.last_layer_token_importance(
                prompt.full_tokens,
                query_start=prompt.query_span[0],
                chunk_spans=prompt.chunk_spans,
            )
            sync_eval(scores)
            selected = select_sliding_window_indices(
                scores,
                prompt.chunk_spans,
                recompute_ratio=r,
                window_size=self.config.cache_clip_window,
            )
            select_ms = (time.perf_counter() - t_sel) * 1000.0
            return self._run_fixed_selective(
                prompt,
                Strategy.CACHE_CLIP,
                selected,
                k_full,
                v_full,
                kv_load_ms,
                select_ms,
                counts,
                capture_kv,
            )

        raise ValueError(f"Unsupported strategy: {strategy}")

    def generate(
        self,
        prompt: AssembledPrompt,
        strategy: Strategy,
        max_new_tokens: int | None = None,
        recompute_ratio: float | None = None,
        shared_prefix: bool | None = None,
        capture_kv: bool = False,
        capture_first_logits: bool = False,
    ) -> tuple[GenerationResult, PrefillResult]:
        """Run prefill + greedy decode and return (GenerationResult, PrefillResult)."""
        max_toks = self.config.max_new_tokens if max_new_tokens is None else max_new_tokens
        prefill_res = self.prefill(
            prompt,
            strategy=strategy,
            recompute_ratio=recompute_ratio,
            shared_prefix=shared_prefix,
            capture_kv=capture_kv,
        )

        gen_tokens, answer_text, first_tok_ms, decode_ms = self.adapter.decode_greedy(
            prefill_res.first_logits,
            prefill_res.kv_cache,
            max_new_tokens=max_toks,
        )

        timings = prefill_res.timings.model_copy()
        timings.prefill_ms += first_tok_ms
        timings.ttft_ms = timings.kv_load_ms + timings.select_ms + timings.prefill_ms
        timings.decode_ms = decode_ms
        timings.total_ms = timings.ttft_ms + timings.decode_ms

        first_logits_list: list[float] | None = None
        if capture_first_logits:
            logits_1d = prefill_res.first_logits[0, -1, :].astype(mx.float32)
            sync_eval(logits_1d)
            first_logits_list = logits_1d.tolist()

        kv_bytes = self._entry_nbytes(prompt.total_tokens)
        gen_result = GenerationResult(
            strategy=strategy,
            answer_text=answer_text.strip(),
            generated_tokens=gen_tokens,
            timings=timings,
            total_input_tokens=prompt.total_tokens,
            recomputed_tokens=prefill_res.recomputed_tokens,
            recompute_ratio_actual=(
                prefill_res.recomputed_tokens / max(1, prompt.total_tokens)
            ),
            prefix_matched_tokens=prefill_res.prefix_matched_tokens,
            selected_indices=prefill_res.selected_indices,
            cache_source_counts=prefill_res.cache_source_counts,
            kv_memory_bytes=kv_bytes,
            first_token_logits=first_logits_list,
        )
        return gen_result, prefill_res
