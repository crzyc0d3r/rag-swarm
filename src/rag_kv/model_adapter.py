"""MLX model adapter exposing layer-level pre-RoPE, selective, and decode primitives."""

from __future__ import annotations

import time
from typing import Any

import mlx.core as mx
from mlx_lm import load as mlx_lm_load
from mlx_lm.models.base import create_causal_mask
from mlx_lm.models.cache import KVCache

from rag_kv.rope import apply_rope_at_positions


def clear_mlx_memory() -> None:
    """Release cached MLX Metal buffers and synchronize."""
    mx.clear_cache()
    mx.synchronize()


def sync_eval(*arrays: mx.array) -> None:
    """Evaluate MLX arrays and synchronize the Metal stream for accurate timing."""
    if arrays:
        mx.eval(*arrays)
    mx.synchronize()


def build_sparse_causal_mask(
    active_indices: mx.array,
    total_len: int,
) -> mx.array:
    """Build boolean causal mask [1, 1, M, total_len] where True means attend."""
    q_pos = active_indices.astype(mx.int32)[:, None]  # [M, 1]
    k_pos = mx.arange(total_len, dtype=mx.int32)[None, :]  # [1, T]
    mask = k_pos <= q_pos  # [M, T]
    return mask[None, None, :, :]


class MLXModelAdapter:
    """Thin adapter around an mlx-lm causal transformer (Qwen2 / Llama family)."""

    def __init__(self, model: Any, tokenizer: Any, model_id: str) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.model_id = model_id

        inner = getattr(model, "model", model)
        self.inner = inner
        self.embed_tokens = inner.embed_tokens
        self.layers = list(inner.layers)
        self.norm = inner.norm
        self.args = getattr(model, "args", None)

        attn0 = self.layers[0].self_attn
        self.num_layers: int = len(self.layers)
        self.num_heads: int = int(attn0.n_heads)
        self.num_kv_heads: int = int(attn0.n_kv_heads)
        self.head_dim: int = int(
            getattr(attn0, "head_dim", None)
            or (self.args.hidden_size // self.num_heads)
        )
        self.hidden_size: int = int(
            getattr(self.args, "hidden_size", self.num_heads * self.head_dim)
        )
        self.dtype: mx.Dtype = self.embed_tokens.weight.dtype
        if self.dtype not in (mx.float16, mx.bfloat16, mx.float32):
            # Quantized embedding weight: infer activation dtype from norm weight
            self.dtype = self.norm.weight.dtype

        self.stop_token_ids: set[int] = set()
        eos_id = getattr(tokenizer, "eos_token_id", None)
        if eos_id is not None:
            if isinstance(eos_id, (list, tuple, set)):
                self.stop_token_ids.update(int(x) for x in eos_id)
            else:
                self.stop_token_ids.add(int(eos_id))
        eos_set = getattr(tokenizer, "eos_token_ids", None)
        if eos_set:
            self.stop_token_ids.update(int(x) for x in eos_set)
        for tok in ("<|im_end|>", "<|endoftext|>", "<|eot_id|>"):
            try:
                tid = tokenizer.convert_tokens_to_ids(tok)
                if isinstance(tid, int) and tid >= 0:
                    self.stop_token_ids.add(tid)
            except Exception:
                pass

    @classmethod
    def from_pretrained(cls, model_id: str) -> MLXModelAdapter:
        """Load an MLX model and tokenizer via mlx_lm.load."""
        model, tokenizer = mlx_lm_load(model_id)
        return cls(model=model, tokenizer=tokenizer, model_id=model_id)

    def dtype_bytes(self) -> int:
        if self.dtype == mx.float32:
            return 4
        return 2

    def embed(self, tokens: mx.array) -> mx.array:
        """Embed token ids [B, L] -> [B, L, hidden_size]."""
        return self.embed_tokens(tokens)

    def lm_head_logits(self, h: mx.array) -> mx.array:
        """Apply final RMSNorm and LM head projection."""
        out = self.norm(h)
        if self.args is not None and getattr(self.args, "tie_word_embeddings", False):
            return self.embed_tokens.as_linear(out)
        if hasattr(self.model, "lm_head"):
            return self.model.lm_head(out)
        return self.embed_tokens.as_linear(out)

    def project_qkv(
        self, layer_idx: int, x: mx.array
    ) -> tuple[mx.array, mx.array, mx.array]:
        """Project normalized hidden state [B, L, D] into [B, H, L, head_dim]."""
        attn = self.layers[layer_idx].self_attn
        B, L, _ = x.shape
        q = attn.q_proj(x).reshape(B, L, attn.n_heads, -1).transpose(0, 2, 1, 3)
        k = attn.k_proj(x).reshape(B, L, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
        v = attn.v_proj(x).reshape(B, L, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
        if hasattr(attn, "q_norm"):
            q = attn.q_norm(q)
        if hasattr(attn, "k_norm"):
            k = attn.k_norm(k)
        return q, k, v

    def apply_rope_contiguous(
        self, layer_idx: int, x: mx.array, offset: int
    ) -> mx.array:
        """Apply layer's native RoPE for contiguous positions [offset, offset + L)."""
        attn = self.layers[layer_idx].self_attn
        return attn.rope(x, offset=offset)

    def compute_v_projection(self, layer_idx: int, h: mx.array) -> mx.array:
        """Compute V tensor [B, H_kv, L, D] after input_layernorm for HKVD scoring."""
        layer = self.layers[layer_idx]
        attn = layer.self_attn
        B, L, _ = h.shape
        x = layer.input_layernorm(h)
        return attn.v_proj(x).reshape(B, L, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)

    def layer_forward_pre_rope(
        self,
        layer_idx: int,
        h: mx.array,
        offset: int,
        prefix_kv: tuple[mx.array, mx.array] | None = None,
    ) -> tuple[mx.array, mx.array, mx.array]:
        """Run one transformer block and return (h_out, k_raw_pre_rope, v)."""
        layer = self.layers[layer_idx]
        attn = layer.self_attn
        B, L, _ = h.shape

        x = layer.input_layernorm(h)
        q, k_raw, v = self.project_qkv(layer_idx, x)

        q_rot = attn.rope(q, offset=offset)
        k_rot = attn.rope(k_raw, offset=offset)

        if prefix_kv is not None:
            k_attn = mx.concatenate([prefix_kv[0], k_rot], axis=2)
            v_attn = mx.concatenate([prefix_kv[1], v], axis=2)
            p_len = prefix_kv[0].shape[2]
            mask = create_causal_mask(L, offset=p_len) if L > 1 else None
        else:
            k_attn, v_attn = k_rot, v
            mask = "causal" if L > 1 else None

        attn_out = mx.fast.scaled_dot_product_attention(
            q_rot, k_attn, v_attn, scale=attn.scale, mask=mask
        )
        attn_out = attn.o_proj(attn_out.transpose(0, 2, 1, 3).reshape(B, L, -1))
        h_mid = h + attn_out
        h_out = h_mid + layer.mlp(layer.post_attention_layernorm(h_mid))
        return h_out, k_raw, v

    def layer_forward_selective(
        self,
        layer_idx: int,
        h_active: mx.array,
        active_indices: mx.array,
        k_full: mx.array,
        v_full: mx.array,
        mask: mx.array | None = None,
    ) -> tuple[mx.array, mx.array, mx.array]:
        """Recompute Q/K/V only for active_indices [M] while attending to full cache [T].

        Does not mutate caller-owned k_full or v_full tensors.
        """
        if h_active.shape[1] == 0:
            return h_active, k_full, v_full

        layer = self.layers[layer_idx]
        attn = layer.self_attn
        B, M, _ = h_active.shape

        x = layer.input_layernorm(h_active)
        q, k_new, v_new = self.project_qkv(layer_idx, x)

        q = apply_rope_at_positions(q, active_indices, attn.rope)
        k_new = apply_rope_at_positions(k_new, active_indices, attn.rope)

        k_upd = mx.array(k_full)
        v_upd = mx.array(v_full)
        k_upd[:, :, active_indices, :] = k_new
        v_upd[:, :, active_indices, :] = v_new

        if mask is None:
            mask = build_sparse_causal_mask(active_indices, k_upd.shape[2])

        attn_out = mx.fast.scaled_dot_product_attention(
            q, k_upd, v_upd, scale=attn.scale, mask=mask
        )
        attn_out = attn.o_proj(attn_out.transpose(0, 2, 1, 3).reshape(B, M, -1))
        h_mid = h_active + attn_out
        h_out = h_mid + layer.mlp(layer.post_attention_layernorm(h_mid))
        return h_out, k_upd, v_upd

    def last_layer_token_importance(
        self,
        full_tokens: list[int],
        query_start: int,
        chunk_spans: list[tuple[int, int]],
        block_size: int = 256,
    ) -> mx.array:
        """Compute auxiliary last-layer attention importance [T] for CacheClip.

        Runs layers 0..L-2 with fast causal SDPA, then computes blocked attention weights
        at the final layer so peak memory stays small even for 8k-12k contexts.
        """
        total_len = len(full_tokens)
        if total_len == 0:
            return mx.zeros((0,), dtype=mx.float32)

        tokens_arr = mx.array(full_tokens, dtype=mx.int32)[None, :]
        h = self.embed(tokens_arr)
        mask = "causal" if total_len > 1 else None
        for layer in self.layers[:-1]:
            h = layer(h, mask=mask, cache=None)

        last_idx = self.num_layers - 1
        last_layer = self.layers[last_idx]
        attn = last_layer.self_attn
        x = last_layer.input_layernorm(h)
        q, k, _ = self.project_qkv(last_idx, x)
        q = attn.rope(q, offset=0)
        k = attn.rope(k, offset=0)

        n_rep = attn.n_heads // attn.n_kv_heads
        if n_rep > 1:
            k_rep = mx.repeat(k, n_rep, axis=1)
        else:
            k_rep = k

        # Query rows start from chunk 1 (if present) or query_start
        scan_start = chunk_spans[1][0] if len(chunk_spans) > 1 else query_start
        importance = mx.zeros((total_len,), dtype=mx.float32)

        for qs in range(scan_start, total_len, block_size):
            qe = min(total_len, qs + block_size)
            q_blk = q[:, :, qs:qe, :]  # [1, H, B_q, D]
            k_sub = k_rep[:, :, :qe, :]  # [1, H, qe, D]

            scores = mx.matmul(q_blk, k_sub.transpose(0, 1, 3, 2)) * attn.scale
            q_pos = mx.arange(qs, qe, dtype=mx.int32)[:, None]
            k_pos = mx.arange(0, qe, dtype=mx.int32)[None, :]
            causal = (k_pos <= q_pos)[None, None, :, :]
            scores = mx.where(causal, scores.astype(mx.float32), -1e9)
            probs = mx.softmax(scores, axis=-1)  # [1, H, B_q, qe]

            row_pos = mx.arange(qs, qe, dtype=mx.float32)
            row_weights = mx.where(row_pos >= float(query_start), 1.0, 0.5)
            weighted = probs * row_weights[None, None, :, None]
            blk_mass = weighted.sum(axis=(0, 1, 2))  # [qe]

            pad_len = total_len - qe
            if pad_len > 0:
                blk_mass = mx.concatenate(
                    [blk_mass, mx.zeros((pad_len,), dtype=mx.float32)]
                )
            importance = importance + blk_mass

        return importance

    def build_mlx_kv_cache(
        self, kv_layers: list[tuple[mx.array, mx.array]]
    ) -> list[KVCache]:
        """Wrap per-layer (K, V) tensors [1, H_kv, T, D] into mlx_lm KVCache objects."""
        caches: list[KVCache] = []
        for k, v in kv_layers:
            c = KVCache()
            c.keys = k
            c.values = v
            c.offset = int(k.shape[2])
            caches.append(c)
        return caches

    def decode_greedy(
        self,
        first_logits: mx.array,
        kv_cache: list[KVCache],
        max_new_tokens: int,
    ) -> tuple[list[int], str, float, float]:
        """Run greedy autoregressive decoding starting from prefill's last-token logits.

        Returns (generated_tokens, decoded_text, first_token_ms, decode_ms).
        """
        t0 = time.perf_counter()
        first_tok_arr = mx.argmax(first_logits[:, -1, :], axis=-1).astype(mx.int32)
        sync_eval(first_tok_arr)
        first_token_ms = (time.perf_counter() - t0) * 1000.0
        first_tok = int(first_tok_arr.item())

        generated: list[int] = [first_tok]
        if first_tok in self.stop_token_ids or max_new_tokens <= 1:
            text = self.tokenizer.decode(generated, skip_special_tokens=True)
            return generated, text, first_token_ms, 0.0

        t_dec0 = time.perf_counter()
        cur = first_tok_arr.reshape(1, 1)
        for _ in range(max_new_tokens - 1):
            logits = self.model(cur, cache=kv_cache)
            next_tok_arr = mx.argmax(logits[:, -1, :], axis=-1).astype(mx.int32)
            sync_eval(next_tok_arr)
            next_tok = int(next_tok_arr.item())
            generated.append(next_tok)
            if next_tok in self.stop_token_ids:
                break
            cur = next_tok_arr.reshape(1, 1)

        decode_ms = (time.perf_counter() - t_dec0) * 1000.0
        text = self.tokenizer.decode(generated, skip_special_tokens=True)
        return generated, text, first_token_ms, decode_ms
