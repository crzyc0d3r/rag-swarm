"""Diagnostics, KV-cache drift, logit divergence, and QA quality metrics."""

from __future__ import annotations

import re
import string
from collections import Counter

import mlx.core as mx
import numpy as np

from rag_kv.types import LayerDriftMetrics

_ARTICLES = {"a", "an", "the"}


def compute_layer_kv_drift(
    kv_test: list[tuple[mx.array, mx.array]],
    kv_oracle: list[tuple[mx.array, mx.array]],
    span: tuple[int, int] | None = None,
) -> list[LayerDriftMetrics]:
    """Compare per-layer K and V tensors against full_prefill oracle over optional token span."""
    metrics: list[LayerDriftMetrics] = []
    for layer_idx, ((k_t, v_t), (k_o, v_o)) in enumerate(zip(kv_test, kv_oracle)):
        if span is not None:
            s, e = span
            k_t_s = k_t[:, :, s:e, :]
            v_t_s = v_t[:, :, s:e, :]
            k_o_s = k_o[:, :, s:e, :]
            v_o_s = v_o[:, :, s:e, :]
        else:
            k_t_s, v_t_s, k_o_s, v_o_s = k_t, v_t, k_o, v_o

        kt_f = k_t_s.astype(mx.float32)
        vt_f = v_t_s.astype(mx.float32)
        ko_f = k_o_s.astype(mx.float32)
        vo_f = v_o_s.astype(mx.float32)

        dk = kt_f - ko_f
        dv = vt_f - vo_f

        k_l2 = mx.sqrt(mx.sum(dk * dk))
        v_l2 = mx.sqrt(mx.sum(dv * dv))
        ko_norm = mx.sqrt(mx.sum(ko_f * ko_f))
        vo_norm = mx.sqrt(mx.sum(vo_f * vo_f))

        k_rel = k_l2 / (ko_norm + 1e-8)
        v_rel = v_l2 / (vo_norm + 1e-8)

        # Token-wise cosine similarity across [H_kv, D]
        k_dot = mx.sum(kt_f * ko_f, axis=(0, 1, 3))
        k_tn = mx.sqrt(mx.sum(kt_f * kt_f, axis=(0, 1, 3)))
        k_on = mx.sqrt(mx.sum(ko_f * ko_f, axis=(0, 1, 3)))
        k_cos = mx.mean(k_dot / (k_tn * k_on + 1e-8))

        v_dot = mx.sum(vt_f * vo_f, axis=(0, 1, 3))
        v_tn = mx.sqrt(mx.sum(vt_f * vt_f, axis=(0, 1, 3)))
        v_on = mx.sqrt(mx.sum(vo_f * vo_f, axis=(0, 1, 3)))
        v_cos = mx.mean(v_dot / (v_tn * v_on + 1e-8))

        mx.eval(k_l2, v_l2, k_rel, v_rel, k_cos, v_cos)
        metrics.append(
            LayerDriftMetrics(
                layer_idx=layer_idx,
                k_l2=float(k_l2.item()),
                v_l2=float(v_l2.item()),
                k_rel_l2=float(k_rel.item()),
                v_rel_l2=float(v_rel.item()),
                k_cosine=float(k_cos.item()),
                v_cosine=float(v_cos.item()),
            )
        )
    return metrics


def _log_softmax_np(x: np.ndarray) -> np.ndarray:
    x_f = np.asarray(x, dtype=np.float64)
    x_max = np.max(x_f)
    shifted = x_f - x_max
    lse = np.log(np.sum(np.exp(shifted)))
    return shifted - lse


def compute_logit_metrics(
    logits_test: list[float] | np.ndarray,
    logits_oracle: list[float] | np.ndarray,
) -> dict[str, float]:
    """Compute D_KL(P_oracle || P_test), top-1 match, and top-5 overlap."""
    lt = np.asarray(logits_test, dtype=np.float64).reshape(-1)
    lo = np.asarray(logits_oracle, dtype=np.float64).reshape(-1)

    log_pt = _log_softmax_np(lt)
    log_po = _log_softmax_np(lo)
    po = np.exp(log_po)

    kl = float(np.sum(po * (log_po - log_pt)))
    kl = max(0.0, kl)

    top1_match = float(int(np.argmax(lt)) == int(np.argmax(lo)))
    top5_t = set(int(i) for i in np.argsort(-lt)[:5])
    top5_o = set(int(i) for i in np.argsort(-lo)[:5])
    top5_overlap = len(top5_t & top5_o) / 5.0

    return {
        "kl_divergence": kl,
        "top1_match": top1_match,
        "top5_overlap": top5_overlap,
    }


def normalize_answer(text: str) -> str:
    """Normalize text for QA evaluation (lowercase, strip punctuation and articles)."""
    lowered = text.lower()
    no_punct = "".join(ch for ch in lowered if ch not in string.punctuation)
    tokens = [tok for tok in no_punct.split() if tok not in _ARTICLES]
    return " ".join(tokens)


def exact_match(pred: str, gold: str) -> float:
    """Return 1.0 if normalized prediction matches normalized gold answer."""
    return float(normalize_answer(pred) == normalize_answer(gold))


def contains_answer(pred: str, gold: str) -> float:
    """Return 1.0 if normalized gold answer appears cleanly inside normalized prediction."""
    ng = normalize_answer(gold)
    np_str = normalize_answer(pred)
    if not ng:
        return 1.0
    pattern = rf"(?:^|\b){re.escape(ng)}(?:\b|$)"
    return float(re.search(pattern, np_str) is not None)


def token_f1(pred: str, gold: str) -> float:
    """Compute bag-of-tokens F1 between normalized prediction and gold answer."""
    p_toks = normalize_answer(pred).split()
    g_toks = normalize_answer(gold).split()
    if not p_toks and not g_toks:
        return 1.0
    if not p_toks or not g_toks:
        return 0.0
    common = Counter(p_toks) & Counter(g_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(p_toks)
    recall = num_same / len(g_toks)
    return (2 * precision * recall) / (precision + recall)


def rouge_l(pred: str, gold: str) -> float:
    """Compute ROUGE-L F1 over normalized tokens using LCS."""
    p_toks = normalize_answer(pred).split()
    g_toks = normalize_answer(gold).split()
    if not p_toks and not g_toks:
        return 1.0
    if not p_toks or not g_toks:
        return 0.0

    m, n = len(p_toks), len(g_toks)
    dp = [0] * (n + 1)
    for i in range(1, m + 1):
        prev = 0
        for j in range(1, n + 1):
            cur = dp[j]
            if p_toks[i - 1] == g_toks[j - 1]:
                dp[j] = prev + 1
            else:
                dp[j] = max(dp[j], dp[j - 1])
            prev = cur
    lcs = dp[n]
    if lcs == 0:
        return 0.0
    prec = lcs / m
    rec = lcs / n
    return (2 * prec * rec) / (prec + rec)


def sequence_token_agreement(toks_a: list[int], toks_b: list[int]) -> float:
    """Position-wise token agreement ratio between two generated token sequences."""
    max_len = max(len(toks_a), len(toks_b))
    if max_len == 0:
        return 1.0
    matches = sum(1 for a, b in zip(toks_a, toks_b) if a == b)
    return matches / max_len


def selection_jaccard(idx_a: list[int], idx_b: list[int]) -> float:
    """Jaccard similarity between two selected token index sets."""
    sa, sb = set(idx_a), set(idx_b)
    if not sa and not sb:
        return 1.0
    union = sa | sb
    return len(sa & sb) / len(union)
