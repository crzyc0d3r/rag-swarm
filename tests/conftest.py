"""Shared fixtures providing a tiny deterministic 4-layer Qwen2 MLX model and tokenizer."""

from __future__ import annotations

import hashlib

import mlx.core as mx
import pytest
from mlx_lm.models.qwen2 import Model, ModelArgs

from rag_kv.model_adapter import MLXModelAdapter


class SyntheticTokenizer:
    """Deterministic byte/word tokenizer supporting ChatML markers for unit tests."""

    def __init__(self, vocab_size: int = 256) -> None:
        self.vocab_size = vocab_size
        self.eos_token_id = 2
        self.eos_token_ids = {2}
        self._special = {
            "<|endoftext|>": 0,
            "<|im_start|>": 1,
            "<|im_end|>": 2,
        }

    def get_vocab(self) -> dict[str, int]:
        vocab = {f"tok_{i}": i for i in range(self.vocab_size)}
        vocab.update(self._special)
        return vocab

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self._special.get(tok, -1)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if not text:
            return []
        out: list[int] = []
        # Split on special markers first
        parts = text.replace("<|im_start|>", " <|im_start|> ").replace("<|im_end|>", " <|im_end|> ").split()
        for part in parts:
            if part in self._special:
                out.append(self._special[part])
            else:
                h = hashlib.blake2b(part.encode("utf-8"), digest_size=2).digest()
                tid = 3 + (int.from_bytes(h, "little") % (self.vocab_size - 3))
                out.append(tid)
        return out

    def decode(self, tokens: list[int], skip_special_tokens: bool = True) -> str:
        words: list[str] = []
        for t in tokens:
            if skip_special_tokens and t in (0, 1, 2):
                continue
            words.append(f"w{t}")
        return " ".join(words)


@pytest.fixture
def tiny_model_and_tokenizer() -> tuple[Model, SyntheticTokenizer]:
    mx.random.seed(42)
    args = ModelArgs(
        model_type="qwen2",
        hidden_size=64,
        num_hidden_layers=4,
        intermediate_size=128,
        num_attention_heads=4,
        rms_norm_eps=1e-6,
        vocab_size=256,
        num_key_value_heads=2,
        max_position_embeddings=512,
        rope_theta=10000.0,
        tie_word_embeddings=True,
    )
    model = Model(args)
    mx.eval(model.parameters())
    return model, SyntheticTokenizer(vocab_size=256)


@pytest.fixture
def tiny_adapter(tiny_model_and_tokenizer) -> MLXModelAdapter:
    model, tok = tiny_model_and_tokenizer
    return MLXModelAdapter(model=model, tokenizer=tok, model_id="synthetic-qwen2-4L")


@pytest.fixture
def tiny_aux_adapter() -> MLXModelAdapter:
    mx.random.seed(7)
    args = ModelArgs(
        model_type="qwen2",
        hidden_size=32,
        num_hidden_layers=2,
        intermediate_size=64,
        num_attention_heads=2,
        rms_norm_eps=1e-6,
        vocab_size=256,
        num_key_value_heads=1,
        max_position_embeddings=512,
        rope_theta=10000.0,
        tie_word_embeddings=True,
    )
    model = Model(args)
    mx.eval(model.parameters())
    return MLXModelAdapter(model=model, tokenizer=SyntheticTokenizer(256), model_id="synthetic-aux-2L")
