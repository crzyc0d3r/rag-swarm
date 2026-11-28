"""Two-tier RAM/disk Chunk KV Store and 16-token chained-hash Paged Prefix Cache."""

from __future__ import annotations

import hashlib
import json
import struct
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx


def kv_memory_bytes(
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    seq_len: int,
    dtype_bytes: int = 2,
) -> int:
    """Exact KV cache byte footprint: 2 * L * H_kv * d_h * T * b."""
    return 2 * int(num_layers) * int(num_kv_heads) * int(head_dim) * int(seq_len) * int(dtype_bytes)


@dataclass
class ChunkKVEntry:
    """Cached per-layer K and V tensors for a prefix or chunk."""

    key: str
    num_tokens: int
    has_rope: bool
    k_layers: list[mx.array]
    v_layers: list[mx.array]
    nbytes: int


class ChunkKVStore:
    """Two-tier (bounded RAM LRU + persistent safetensors disk) chunk KV store."""

    def __init__(
        self,
        ram_budget_bytes: int = 4 * 1024**3,
        disk_dir: Path | None = None,
    ) -> None:
        self.ram_budget_bytes = max(1024, int(ram_budget_bytes))
        self.disk_dir = Path(disk_dir) if disk_dir is not None else None
        self._ram: OrderedDict[str, ChunkKVEntry] = OrderedDict()
        self._ram_bytes: int = 0
        self.ram_hits: int = 0
        self.disk_hits: int = 0
        self.misses: int = 0
        self.evictions: int = 0

    @staticmethod
    def make_key(
        model_id: str,
        prefix_hash: str,
        chunk_hash: str,
        shared_prefix: bool = True,
    ) -> str:
        """Build deterministic SHA-256 key for a (model, prefix, chunk) tuple."""
        raw = f"{model_id}|{prefix_hash}|{chunk_hash}|{int(shared_prefix)}".encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def _paths(self, key: str) -> tuple[Path, Path]:
        assert self.disk_dir is not None
        return self.disk_dir / f"{key}.safetensors", self.disk_dir / f"{key}.meta.json"

    def _insert_ram(self, entry: ChunkKVEntry) -> None:
        if entry.key in self._ram:
            old = self._ram.pop(entry.key)
            self._ram_bytes -= old.nbytes

        while self._ram and (self._ram_bytes + entry.nbytes > self.ram_budget_bytes):
            _, evicted = self._ram.popitem(last=False)
            self._ram_bytes -= evicted.nbytes
            self.evictions += 1

        self._ram[entry.key] = entry
        self._ram.move_to_end(entry.key)
        self._ram_bytes += entry.nbytes

    def put(self, entry: ChunkKVEntry, persist: bool = True) -> None:
        """Store an entry in RAM LRU and optionally persist to safetensors on disk."""
        self._insert_ram(entry)
        if persist and self.disk_dir is not None:
            self.disk_dir.mkdir(parents=True, exist_ok=True)
            st_path, meta_path = self._paths(entry.key)
            tensors: dict[str, mx.array] = {}
            for idx, (k, v) in enumerate(zip(entry.k_layers, entry.v_layers)):
                tensors[f"k_{idx}"] = k
                tensors[f"v_{idx}"] = v
            mx.save_safetensors(str(st_path), tensors)
            meta = {
                "key": entry.key,
                "num_tokens": entry.num_tokens,
                "has_rope": entry.has_rope,
                "num_layers": len(entry.k_layers),
                "nbytes": entry.nbytes,
            }
            meta_path.write_text(json.dumps(meta), encoding="utf-8")

    def get(self, key: str) -> tuple[ChunkKVEntry | None, str]:
        """Fetch an entry from RAM or disk. Returns (entry, 'ram'|'disk'|'miss')."""
        if key in self._ram:
            entry = self._ram[key]
            self._ram.move_to_end(key)
            self.ram_hits += 1
            return entry, "ram"

        if self.disk_dir is not None:
            st_path, meta_path = self._paths(key)
            if st_path.exists() and meta_path.exists():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                loaded = mx.load(str(st_path))
                num_layers = int(meta["num_layers"])
                k_layers = [loaded[f"k_{i}"] for i in range(num_layers)]
                v_layers = [loaded[f"v_{i}"] for i in range(num_layers)]
                entry = ChunkKVEntry(
                    key=key,
                    num_tokens=int(meta["num_tokens"]),
                    has_rope=bool(meta["has_rope"]),
                    k_layers=k_layers,
                    v_layers=v_layers,
                    nbytes=int(meta["nbytes"]),
                )
                self._insert_ram(entry)
                self.disk_hits += 1
                return entry, "disk"

        self.misses += 1
        return None, "miss"

    def clear_ram(self) -> None:
        """Evict all RAM-cached entries while keeping disk files intact."""
        self._ram.clear()
        self._ram_bytes = 0

    def clear_all(self) -> None:
        """Clear both RAM and disk caches."""
        self.clear_ram()
        if self.disk_dir is not None and self.disk_dir.exists():
            for path in self.disk_dir.glob("*.safetensors"):
                path.unlink(missing_ok=True)
            for path in self.disk_dir.glob("*.meta.json"):
                path.unlink(missing_ok=True)
        self.ram_hits = 0
        self.disk_hits = 0
        self.misses = 0
        self.evictions = 0

    def stats(self) -> dict[str, int]:
        """Return cache occupancy and hit/miss counters."""
        disk_entries = 0
        disk_bytes = 0
        if self.disk_dir is not None and self.disk_dir.exists():
            for path in self.disk_dir.glob("*.safetensors"):
                disk_entries += 1
                disk_bytes += path.stat().st_size
        return {
            "ram_entries": len(self._ram),
            "ram_bytes": self._ram_bytes,
            "ram_budget_bytes": self.ram_budget_bytes,
            "disk_entries": disk_entries,
            "disk_bytes": disk_bytes,
            "ram_hits": self.ram_hits,
            "disk_hits": self.disk_hits,
            "misses": self.misses,
            "evictions": self.evictions,
        }


@dataclass
class _PrefixBlock:
    block_hash: str
    kv_layers: list[tuple[mx.array, mx.array]]


class PagedPrefixCache:
    """Fixed-size paged block KV cache with chained SHA-256 prefix hashing (vLLM-style)."""

    def __init__(self, block_size: int = 16, max_blocks: int = 4096) -> None:
        self.block_size = max(1, int(block_size))
        self.max_blocks = max(1, int(max_blocks))
        self._blocks: OrderedDict[str, _PrefixBlock] = OrderedDict()
        self.block_hits: int = 0
        self.block_misses: int = 0

    @staticmethod
    def _next_hash(prev_hash: bytes, block_tokens: list[int]) -> bytes:
        packed = struct.pack(f"<{len(block_tokens)}I", *[int(t) & 0xFFFFFFFF for t in block_tokens])
        return hashlib.sha256(prev_hash + packed).digest()

    def match_prefix(
        self, tokens: list[int]
    ) -> tuple[int, list[tuple[mx.array, mx.array]] | None]:
        """Return (matched_token_count, concatenated_kv_layers) for longest full-block prefix.

        Leaves at least 1 trailing token un-cached if an exact full match occurs so that
        suffix prefill can emit logits for the final prompt position.
        """
        n_full_blocks = len(tokens) // self.block_size
        if n_full_blocks == 0:
            return 0, None

        prev = b"\x00" * 32
        matched_blocks: list[_PrefixBlock] = []
        for idx in range(n_full_blocks):
            start = idx * self.block_size
            block_toks = tokens[start : start + self.block_size]
            prev = self._next_hash(prev, block_toks)
            key = prev.hex()
            if key not in self._blocks:
                self.block_misses += 1
                break
            blk = self._blocks[key]
            self._blocks.move_to_end(key)
            matched_blocks.append(blk)
            self.block_hits += 1

        if not matched_blocks:
            return 0, None

        # Ensure at least one token remains for suffix logits computation
        if len(matched_blocks) * self.block_size == len(tokens):
            matched_blocks.pop()
        if not matched_blocks:
            return 0, None

        num_layers = len(matched_blocks[0].kv_layers)
        kv_layers: list[tuple[mx.array, mx.array]] = []
        for layer_idx in range(num_layers):
            ks = mx.concatenate([b.kv_layers[layer_idx][0] for b in matched_blocks], axis=2)
            vs = mx.concatenate([b.kv_layers[layer_idx][1] for b in matched_blocks], axis=2)
            kv_layers.append((ks, vs))

        return len(matched_blocks) * self.block_size, kv_layers

    def insert_prefix(
        self,
        tokens: list[int],
        kv_layers: list[tuple[mx.array, mx.array]],
    ) -> int:
        """Insert all full block_size blocks from a prefilled sequence into the cache."""
        n_full_blocks = len(tokens) // self.block_size
        if n_full_blocks == 0:
            return 0

        prev = b"\x00" * 32
        inserted = 0
        for idx in range(n_full_blocks):
            start = idx * self.block_size
            end = start + self.block_size
            block_toks = tokens[start:end]
            prev = self._next_hash(prev, block_toks)
            key = prev.hex()
            if key in self._blocks:
                self._blocks.move_to_end(key)
                continue

            sliced = [
                (k[:, :, start:end, :], v[:, :, start:end, :])
                for k, v in kv_layers
            ]
            while len(self._blocks) >= self.max_blocks:
                self._blocks.popitem(last=False)
            self._blocks[key] = _PrefixBlock(block_hash=key, kv_layers=sliced)
            inserted += 1
        return inserted

    def clear(self) -> None:
        self._blocks.clear()
        self.block_hits = 0
        self.block_misses = 0

    def stats(self) -> dict[str, int]:
        return {
            "blocks_cached": len(self._blocks),
            "block_size": self.block_size,
            "max_blocks": self.max_blocks,
            "block_hits": self.block_hits,
            "block_misses": self.block_misses,
        }
