"""Unit tests verifying selective prefill exactness, CacheBlend HKVD, sink ablation, and all 6 strategies."""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx

from rag_kv.config import EngineConfig, Strategy
from rag_kv.kv_store import ChunkKVStore
from rag_kv.metrics import compute_layer_kv_drift
from rag_kv.pipeline import PromptAssembler
from rag_kv.strategies import SelectivePrefillEngine
from rag_kv.types import Chunk


def _build_prompt(adapter, n_chunks: int = 3):
    assembler = PromptAssembler(adapter.tokenizer, "You are helpful.")
    chunks = [
        Chunk(
            chunk_id=f"c{i}",
            doc_id=f"d{i}",
            text=f"alpha bravo charlie delta echo foxtrot chunk {i} value {100 + i} protocol {i}",
            chunk_hash=f"hash_{i}",
            chunk_index=i,
        )
        for i in range(n_chunks)
    ]
    return assembler.assemble(chunks, "what is protocol value")


def test_full_recompute_equals_oracle_and_chunk0_is_exact(
    tiny_adapter, tiny_aux_adapter, tmp_path: Path
) -> None:
    prompt = _build_prompt(tiny_adapter, n_chunks=3)
    cfg = EngineConfig(
        model_id=tiny_adapter.model_id,
        aux_model_id=tiny_aux_adapter.model_id,
        recompute_ratio=1.0,
        kv_disk_dir=tmp_path / "kv",
        max_new_tokens=6,
    )
    store = ChunkKVStore(disk_dir=cfg.kv_disk_dir)
    engine = SelectivePrefillEngine(
        tiny_adapter, cfg, store, aux_adapter=tiny_aux_adapter
    )

    oracle = engine.prefill(prompt, Strategy.FULL_PREFILL, capture_kv=True)
    assert oracle.captured_kv is not None

    # Chunk 0 under naive_splice (with shared prefix) must be bit/float-exact vs full_prefill
    naive = engine.prefill(prompt, Strategy.NAIVE_SPLICE, shared_prefix=True, capture_kv=True)
    assert naive.captured_kv is not None
    c0_drift = compute_layer_kv_drift(naive.captured_kv, oracle.captured_kv, span=prompt.chunk_spans[0])
    for m in c0_drift:
        assert m.k_l2 < 1e-4
        assert m.v_l2 < 1e-4

    # With r=1.0, EPIC, CacheBlend, and CacheClip must match oracle logits and all-layer KVs
    for strat in (Strategy.EPIC, Strategy.CACHE_BLEND, Strategy.CACHE_CLIP):
        res = engine.prefill(prompt, strat, recompute_ratio=1.0, capture_kv=True)
        assert res.captured_kv is not None
        mx.eval(res.first_logits, oracle.first_logits)
        logit_err = mx.max(mx.abs(res.first_logits - oracle.first_logits)).item()
        assert logit_err < 1e-4, f"{strat} logit_err={logit_err}"

        drift = compute_layer_kv_drift(res.captured_kv, oracle.captured_kv)
        for m in drift:
            assert m.k_l2 < 1e-4
            assert m.v_l2 < 1e-4


def test_cache_blend_layer0_vs_layer1_hkvd_deviation(tiny_adapter, tmp_path: Path) -> None:
    prompt = _build_prompt(tiny_adapter, n_chunks=3)
    cfg = EngineConfig(model_id=tiny_adapter.model_id, kv_disk_dir=tmp_path / "kv")
    store = ChunkKVStore(disk_dir=cfg.kv_disk_dir)
    engine = SelectivePrefillEngine(tiny_adapter, cfg, store)

    k_full, v_full, _, _ = engine.assemble_spliced_kv(prompt, shared_prefix=True)
    c1_start = prompt.chunk_spans[1][0]
    q_start, q_end = prompt.query_span
    n_recomp = q_start - c1_start

    # Layer 0 V projection on embedded tokens must have ~0 deviation vs cached V[0]
    toks = mx.array(prompt.full_tokens[c1_start:q_start], dtype=mx.int32)[None, :]
    h0 = tiny_adapter.embed(toks)
    v0_new = tiny_adapter.compute_v_projection(0, h0)
    v0_cached = v_full[0][:, :, c1_start:q_start, :]
    mx.eval(v0_new, v0_cached)
    assert mx.max(mx.abs(v0_new - v0_cached)).item() < 1e-5

    # After Layer 0 contextualizes across chunks, Layer 1 V projection deviates strictly > 0
    l0_idx = mx.arange(c1_start, q_end, dtype=mx.int32)
    h_all = tiny_adapter.embed(mx.array(prompt.full_tokens[c1_start:q_end], dtype=mx.int32)[None, :])
    h1, _, _ = tiny_adapter.layer_forward_selective(0, h_all, l0_idx, k_full[0], v_full[0])
    v1_new = tiny_adapter.compute_v_projection(1, h1[:, :n_recomp, :])
    v1_cached = v_full[1][:, :, c1_start:q_start, :]
    mx.eval(v1_new, v1_cached)
    assert mx.max(mx.abs(v1_new - v1_cached)).item() > 1e-4


def test_all_6_strategies_generate_and_drift_monotonic(
    tiny_adapter, tiny_aux_adapter, tmp_path: Path
) -> None:
    prompt = _build_prompt(tiny_adapter, n_chunks=4)
    cfg = EngineConfig(
        model_id=tiny_adapter.model_id,
        aux_model_id=tiny_aux_adapter.model_id,
        recompute_ratio=0.25,
        kv_disk_dir=tmp_path / "kv",
        max_new_tokens=5,
    )
    store = ChunkKVStore(disk_dir=cfg.kv_disk_dir)
    engine = SelectivePrefillEngine(
        tiny_adapter, cfg, store, aux_adapter=tiny_aux_adapter
    )

    oracle_gen, oracle_pre = engine.generate(
        prompt, Strategy.FULL_PREFILL, capture_kv=True, capture_first_logits=True
    )
    assert len(oracle_gen.generated_tokens) == 5

    for strat in Strategy:
        gen_res, _ = engine.generate(prompt, strat, max_new_tokens=5)
        assert len(gen_res.generated_tokens) >= 1
        assert gen_res.total_input_tokens == prompt.total_tokens

    # Drift decreases monotonically from r=0.0 -> r=0.5 -> r=1.0
    assert oracle_pre.captured_kv is not None
    drifts: list[float] = []
    for ratio in (0.0, 0.5, 1.0):
        res = engine.prefill(prompt, Strategy.CACHE_BLEND, recompute_ratio=ratio, capture_kv=True)
        assert res.captured_kv is not None
        lm = compute_layer_kv_drift(res.captured_kv, oracle_pre.captured_kv)
        mean_v = sum(m.v_rel_l2 for m in lm) / len(lm)
        drifts.append(mean_v)
    assert drifts[0] > drifts[1] > drifts[2]
    assert drifts[2] < 1e-4

    # Attention-sink ablation: shared_prefix_precompute=False increases chunk-0 drift
    no_pfx = engine.prefill(
        prompt, Strategy.NAIVE_SPLICE, shared_prefix=False, capture_kv=True
    )
    with_pfx = engine.prefill(
        prompt, Strategy.NAIVE_SPLICE, shared_prefix=True, capture_kv=True
    )
    assert no_pfx.captured_kv is not None and with_pfx.captured_kv is not None
    d_no_pfx = compute_layer_kv_drift(
        no_pfx.captured_kv, oracle_pre.captured_kv, span=prompt.chunk_spans[0]
    )
    d_with_pfx = compute_layer_kv_drift(
        with_pfx.captured_kv, oracle_pre.captured_kv, span=prompt.chunk_spans[0]
    )
    assert sum(m.v_rel_l2 for m in d_no_pfx) > sum(m.v_rel_l2 for m in d_with_pfx) + 1e-3
