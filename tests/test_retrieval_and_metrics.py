"""Unit tests for chunking, HashEmbedder, VectorIndex, metrics, and offline datasets."""

from __future__ import annotations

from rag_kv.datasets import (
    build_multihop_qa_dataset,
    build_niah_scaling_dataset,
    build_prefix_thrash_dataset,
)
from rag_kv.metrics import (
    compute_logit_metrics,
    contains_answer,
    exact_match,
    rouge_l,
    selection_jaccard,
    sequence_token_agreement,
    token_f1,
)
from rag_kv.pipeline import PromptAssembler
from rag_kv.retrieval import HashEmbedder, RagRetriever, chunk_document
from rag_kv.types import Document


def test_chunking_and_vector_retrieval() -> None:
    docs, cases = build_multihop_qa_dataset()
    assert len(docs) == 20
    assert len(cases) == 8

    chunks = []
    for doc in docs:
        chunks.extend(chunk_document(doc, chunk_size_chars=1200, overlap_chars=150))
    assert len(chunks) >= 20

    retriever = RagRetriever(embedder=HashEmbedder(dim=256), reranker=None)
    emb_ms = retriever.index_chunks(chunks)
    assert emb_ms >= 0.0

    results, q_emb_ms, srch_ms, rr_ms = retriever.retrieve(
        cases[0].question, top_k_retrieve=8, top_k_final=4, use_reranker=False
    )
    assert len(results) == 4
    assert q_emb_ms >= 0.0 and srch_ms >= 0.0 and rr_ms == 0.0
    # Verify Project Kestrel doc is retrieved
    assert any(r.chunk.doc_id == "doc_01_kestrel" for r in results)

    # Test single short document edge case
    short_chunks = chunk_document(Document(doc_id="s", text="short text"))
    assert len(short_chunks) == 1


def test_qa_and_logit_metrics() -> None:
    assert exact_match("The 9472.", "9472") == 1.0
    assert contains_answer("Bind the drain socket to emergency port 9472.", "9472") == 1.0
    assert contains_answer("Use port 94720.", "9472") == 0.0
    assert token_f1("64 GB per host", "64 GB") > 0.5
    assert rouge_l("1800 seconds idle ttl", "1800 seconds") > 0.5
    assert sequence_token_agreement([1, 2, 3, 4], [1, 2, 9, 4]) == 0.75
    assert selection_jaccard([1, 2, 3], [2, 3, 4]) == 0.5

    lm_identical = compute_logit_metrics([1.0, 3.0, 0.5, -1.0, 0.0], [1.0, 3.0, 0.5, -1.0, 0.0])
    assert lm_identical["kl_divergence"] < 1e-9
    assert lm_identical["top1_match"] == 1.0
    assert lm_identical["top5_overlap"] == 1.0


def test_prefix_thrash_and_niah_datasets(tiny_adapter) -> None:
    chunks, pt_cases = build_prefix_thrash_dataset()
    assert len(chunks) == 8
    assert len(pt_cases) == 6

    assembler = PromptAssembler(tiny_adapter.tokenizer, "System prompt.")
    scaling = build_niah_scaling_dataset(assembler, target_lengths=[512, 1024])
    assert len(scaling) == 2
    assert scaling[1].prompt.total_tokens > scaling[0].prompt.total_tokens
    # Ensure exact span reconstruction
    p = scaling[0].prompt
    rebuilt = list(p.prefix_tokens)
    for toks in p.chunk_tokens_list:
        rebuilt.extend(toks)
    rebuilt.extend(p.query_tokens)
    assert rebuilt == p.full_tokens
