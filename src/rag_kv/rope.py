"""Exact Rotary Position Embedding (RoPE) utilities for arbitrary token positions and shifts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import mlx.core as mx


@dataclass(frozen=True)
class RoPEParams:
    """Extracted RoPE hyperparameters from an MLX RoPE module."""

    dims: int
    traditional: bool
    base: float
    scale: float
    freqs: mx.array | None = None
    input_scale: float = 1.0


def extract_rope_params(rope_module: Any) -> RoPEParams:
    """Extract RoPE configuration from nn.RoPE or mlx_lm RoPE variants."""
    dims = getattr(rope_module, "dims", getattr(rope_module, "dim", None))
    if dims is None:
        raise ValueError(f"Unsupported RoPE module without dims/dim: {type(rope_module)}")

    traditional = bool(getattr(rope_module, "traditional", False))
    base_attr = getattr(rope_module, "base", 10000.0)
    base = float(base_attr) if base_attr is not None else 10000.0
    scale = float(getattr(rope_module, "scale", 1.0))

    freqs = getattr(rope_module, "_freqs", getattr(rope_module, "freqs", None))
    input_scale = float(
        getattr(rope_module, "_scale", getattr(rope_module, "mscale", 1.0))
    )
    return RoPEParams(
        dims=int(dims),
        traditional=traditional,
        base=base,
        scale=scale,
        freqs=freqs,
        input_scale=input_scale,
    )


def compute_inv_freqs(params: RoPEParams) -> mx.array:
    """Compute float32 inverse frequencies of shape [dims // 2]."""
    if params.freqs is not None:
        return 1.0 / params.freqs.astype(mx.float32)
    exponents = mx.arange(0, params.dims, 2, dtype=mx.float32) / float(params.dims)
    return 1.0 / (params.base ** exponents)


def apply_rope_at_positions(
    x: mx.array,
    positions: mx.array,
    rope_module: Any,
    apply_input_scale: bool = True,
) -> mx.array:
    """Apply RoPE to tensor x [B, H, M, head_dim] at arbitrary integer positions [M].

    Uses float32 trigonometric arithmetic for numerical parity with mx.fast.rope.
    """
    if x.shape[2] == 0:
        return x

    params = extract_rope_params(rope_module)
    dims = params.dims
    inv_freqs = compute_inv_freqs(params)

    pos_f = positions.astype(mx.float32) * params.scale
    angles = pos_f[:, None] * inv_freqs[None, :]  # [M, dims // 2]
    cos = mx.cos(angles)[None, None, :, :]
    sin = mx.sin(angles)[None, None, :, :]

    x_rot = x[..., :dims].astype(mx.float32)
    if apply_input_scale and params.input_scale != 1.0:
        x_rot = x_rot * params.input_scale

    if params.traditional:
        x1 = x_rot[..., 0::2]
        x2 = x_rot[..., 1::2]
        o1 = x1 * cos - x2 * sin
        o2 = x1 * sin + x2 * cos
        rotated = mx.stack([o1, o2], axis=-1).reshape(x_rot.shape)
    else:
        half = dims // 2
        x1 = x_rot[..., :half]
        x2 = x_rot[..., half:]
        o1 = x1 * cos - x2 * sin
        o2 = x1 * sin + x2 * cos
        rotated = mx.concatenate([o1, o2], axis=-1)

    if dims < x.shape[-1]:
        x_pass = x[..., dims:].astype(mx.float32)
        out = mx.concatenate([rotated, x_pass], axis=-1)
    else:
        out = rotated
    return out.astype(x.dtype)


def shift_rope_keys(k_rot: mx.array, delta: int, rope_module: Any) -> mx.array:
    """Shift already-rotated keys k_rot [B, H, M, D] by a constant position offset delta.

    Applies rotation by the constant angle delta * inv_freq to every token in k_rot,
    which differs from rope_module(k_rot, offset=delta) (that would add delta + j).
    """
    if delta == 0 or k_rot.shape[2] == 0:
        return k_rot
    positions = mx.full((k_rot.shape[2],), delta, dtype=mx.int32)
    return apply_rope_at_positions(
        k_rot, positions, rope_module, apply_input_scale=False
    )
