"""Unit tests for RoPE arbitrary-position application and constant-offset key shifting."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import pytest

from rag_kv.rope import apply_rope_at_positions, shift_rope_keys


@pytest.mark.parametrize("traditional", [False, True])
@pytest.mark.parametrize("dims,head_dim", [(16, 16), (8, 16)])
def test_apply_rope_at_positions_matches_nn_rope(
    traditional: bool, dims: int, head_dim: int
) -> None:
    mx.random.seed(0)
    rope = nn.RoPE(dims=dims, traditional=traditional, base=10000.0, scale=1.0)
    x = mx.random.normal((1, 3, 12, head_dim), dtype=mx.float32)

    offset = 7
    ref = rope(x, offset=offset)
    positions = mx.arange(offset, offset + 12, dtype=mx.int32)
    got = apply_rope_at_positions(x, positions, rope)

    # Non-contiguous subset check
    sub_idx = mx.array([2, 5, 9], dtype=mx.int32)
    got_sub = apply_rope_at_positions(x[:, :, sub_idx, :], offset + sub_idx, rope)
    ref_sub = ref[:, :, sub_idx, :]

    mx.eval(ref, got, got_sub, ref_sub)
    max_err = mx.max(mx.abs(ref - got)).item()
    sub_err = mx.max(mx.abs(ref_sub - got_sub)).item()
    assert max_err < 1e-5
    assert sub_err < 1e-5


@pytest.mark.parametrize("traditional", [False, True])
@pytest.mark.parametrize("delta", [13, -5])
def test_shift_rope_keys_positive_and_negative(traditional: bool, delta: int) -> None:
    mx.random.seed(1)
    rope = nn.RoPE(dims=16, traditional=traditional, base=50000.0, scale=1.0)
    k_raw = mx.random.normal((1, 2, 10, 16), dtype=mx.float32)

    orig_offset = 10
    k_at_orig = rope(k_raw, offset=orig_offset)
    k_shifted = shift_rope_keys(k_at_orig, delta=delta, rope_module=rope)
    k_direct = rope(k_raw, offset=orig_offset + delta)

    mx.eval(k_shifted, k_direct)
    err = mx.max(mx.abs(k_shifted - k_direct)).item()
    assert err < 1e-5

    # Ensure calling rope(k_at_orig, offset=delta) is NOT equivalent (it adds delta + j)
    wrong = rope(k_at_orig, offset=delta)
    mx.eval(wrong)
    assert mx.max(mx.abs(wrong - k_direct)).item() > 1e-2
