"""Unit tests for two-tier ChunkKVStore and 16-token chained-hash PagedPrefixCache."""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx

from rag_kv.kv_store import (
    ChunkKVEntry,
    ChunkKVStore,
    PagedPrefixCache,
    kv_memory_bytes,
)


def _dummy_entry(key: str, num_tokens: int, num_layers: int = 2) -> ChunkKVEntry:
    k_layers = [mx.ones((1, 2, num_tokens, 8), dtype=mx.float16) for _ in range(num_layers)]
    v_layers = [mx.full((1, 2, num_tokens, 8), 2.0, dtype=mx.float16) for _ in range(num_layers)]
    mx.eval(*k_layers, *v_layers)
    nbytes = kv_memory_bytes(num_layers, 2, 8, num_tokens, dtype_bytes=2)
    return ChunkKVEntry(
        key=key,
        num_tokens=num_tokens,
        has_rope=False,
        k_layers=k_layers,
        v_layers=v_layers,
        nbytes=nbytes,
    )


def test_kv_memory_bytes_formula() -> None:
    # 32 layers, 32 heads, head_dim=128, 8000 tokens, fp16 (2 bytes) => ~4.0 GiB (exact 4,194,304,000 B)
    assert kv_memory_bytes(32, 32, 128, 8000, 2) == 2 * 32 * 32 * 128 * 8000 * 2


def test_chunk_kv_store_lru_and_disk_reload(tmp_path: Path) -> None:
    # Each 4-token entry with 2 layers, 2 kv_heads, dim 8, fp16 = 512 bytes
    per_entry = kv_memory_bytes(2, 2, 8, 4, 2)
    assert per_entry == 512

    store = ChunkKVStore(ram_budget_bytes=per_entry * 2, disk_dir=tmp_path)
    e1 = _dummy_entry("k1", 4)
    e2 = _dummy_entry("k2", 4)
    e3 = _dummy_entry("k3", 4)

    store.put(e1, persist=True)
    store.put(e2, persist=True)
    # Touch k1 so k2 becomes LRU
    got1, src1 = store.get("k1")
    assert got1 is not None and src1 == "ram"

    # Inserting k3 must evict k2 from RAM, keeping k1 and k3
    store.put(e3, persist=True)
    stats = store.stats()
    assert stats["ram_entries"] == 2
    assert stats["ram_bytes"] == per_entry * 2
    assert stats["evictions"] == 1
    assert stats["disk_entries"] == 3

    # Clear RAM completely and reload from .safetensors disk
    store.clear_ram()
    assert store.stats()["ram_entries"] == 0

    reloaded, src_disk = store.get("k2")
    assert reloaded is not None and src_disk == "disk"
    assert reloaded.num_tokens == 4
    assert len(reloaded.k_layers) == 2
    mx.eval(reloaded.k_layers[0], e2.k_layers[0])
    assert mx.max(mx.abs(reloaded.k_layers[0] - e2.k_layers[0])).item() == 0.0
    assert mx.max(mx.abs(reloaded.v_layers[1] - e2.v_layers[1])).item() == 0.0

    store.clear_all()
    assert store.stats()["disk_entries"] == 0


def test_paged_prefix_cache_chained_hashing_and_reorder_miss() -> None:
    cache = PagedPrefixCache(block_size=16, max_blocks=32)
    # 64 tokens = 4 blocks of 16
    sys_toks = list(range(10, 26))  # 16
    d1 = list(range(100, 116))  # 16
    d2 = list(range(200, 216))  # 16
    q = list(range(300, 316))  # 16

    seq_a = sys_toks + d1 + d2 + q
    kv = [
        (
            mx.ones((1, 2, len(seq_a), 8), dtype=mx.float16),
            mx.ones((1, 2, len(seq_a), 8), dtype=mx.float16),
        )
        for _ in range(2)
    ]
    inserted = cache.insert_prefix(seq_a, kv)
    assert inserted == 4

    # Same prefix + different trailing query => matches 3 blocks (48 tokens)
    seq_b = sys_toks + d1 + d2 + list(range(400, 416))
    matched_b, kv_b = cache.match_prefix(seq_b)
    assert matched_b == 48
    assert kv_b is not None and kv_b[0][0].shape[2] == 48

    # Reordered chunks: d2 before d1 => matches ONLY sys_toks (16 tokens)
    seq_reordered = sys_toks + d2 + d1 + q
    matched_r, _ = cache.match_prefix(seq_reordered)
    assert matched_r == 16
