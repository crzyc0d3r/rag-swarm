"""Token-boundary-safe prompt assembly and end-to-end RAG pipeline."""

from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Any

from rag_kv.config import EngineConfig, RetrievalConfig, Strategy
from rag_kv.kv_store import ChunkKVStore
from rag_kv.retrieval import (
    FastCrossEncoderReranker,
    FastEmbedder,
    RagRetriever,
    chunk_document,
)
from rag_kv.strategies import SelectivePrefillEngine
from rag_kv.types import (
    AssembledPrompt,
    Chunk,
    Document,
    GenerationResult,
    PrefillResult,
)


class PromptAssembler:
    """Assemble prompts from independently tokenized prefix, chunks, and query.

    Chunk token spans never merge across boundaries with adjacent chunks or the query,
    guaranteeing exact 1-to-1 alignment with precomputed chunk KV caches.
    """

    def __init__(self, tokenizer: Any, system_prompt: str) -> None:
        self.tokenizer = tokenizer
        self.system_prompt = system_prompt
        self._use_chatml = self._detect_chatml(tokenizer)

        if self._use_chatml:
            prefix_text = f"<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\nContext:\n"
        else:
            prefix_text = f"System: {system_prompt}\n\nContext:\n"

        self.prefix_text = prefix_text
        self.prefix_tokens: list[int] = self._encode(prefix_text)
        if not self.prefix_tokens:
            self.prefix_tokens = [1]
        self.prefix_hash: str = hashlib.sha256(prefix_text.encode("utf-8")).hexdigest()

    @staticmethod
    def _detect_chatml(tokenizer: Any) -> bool:
        try:
            vocab = tokenizer.get_vocab()
            return "<|im_start|>" in vocab and "<|im_end|>" in vocab
        except Exception:
            return False

    def _encode(self, text: str) -> list[int]:
        try:
            return [int(t) for t in self.tokenizer.encode(text, add_special_tokens=False)]
        except TypeError:
            return [int(t) for t in self.tokenizer.encode(text)]

    def encode_chunk(self, chunk_text: str) -> list[int]:
        """Tokenize one chunk with a position-invariant delimiter."""
        formatted = f"\n---\n{chunk_text}\n"
        toks = self._encode(formatted)
        return toks if toks else [1]

    def encode_query(self, question: str) -> list[int]:
        """Tokenize the user question and assistant prompt turn."""
        if self._use_chatml:
            q_text = (
                f"\n---\nQuestion: {question}\n"
                "Answer concisely using only the provided context.<|im_end|>\n"
                "<|im_start|>assistant\n"
            )
        else:
            q_text = (
                f"\n---\nQuestion: {question}\n"
                "Answer concisely using only the provided context.\nAnswer:"
            )
        toks = self._encode(q_text)
        return toks if toks else [1]

    def assemble(self, chunks: list[Chunk], question: str) -> AssembledPrompt:
        """Assemble exact token sequence and boundary spans from chunks and question."""
        full_tokens: list[int] = list(self.prefix_tokens)
        chunk_ids: list[str] = []
        chunk_hashes: list[str] = []
        chunk_tokens_list: list[list[int]] = []
        chunk_spans: list[tuple[int, int]] = []

        for chunk in chunks:
            c_toks = self.encode_chunk(chunk.text)
            start = len(full_tokens)
            full_tokens.extend(c_toks)
            end = len(full_tokens)
            chunk_ids.append(chunk.chunk_id)
            chunk_hashes.append(chunk.chunk_hash)
            chunk_tokens_list.append(c_toks)
            chunk_spans.append((start, end))

        q_toks = self.encode_query(question)
        q_start = len(full_tokens)
        full_tokens.extend(q_toks)
        q_end = len(full_tokens)

        return AssembledPrompt(
            prefix_tokens=list(self.prefix_tokens),
            prefix_hash=self.prefix_hash,
            chunk_ids=chunk_ids,
            chunk_hashes=chunk_hashes,
            chunk_tokens_list=chunk_tokens_list,
            chunk_spans=chunk_spans,
            query_tokens=q_toks,
            query_span=(q_start, q_end),
            full_tokens=full_tokens,
        )


class RagPipeline:
    """Complete RAG pipeline integrating retrieval, prompt assembly, and KV prefill."""

    def __init__(
        self,
        adapter: Any,
        engine_config: EngineConfig | None = None,
        retrieval_config: RetrievalConfig | None = None,
        retriever: RagRetriever | None = None,
        kv_store: ChunkKVStore | None = None,
        engine: SelectivePrefillEngine | None = None,
    ) -> None:
        self.adapter = adapter
        self.engine_config = engine_config or EngineConfig(model_id=adapter.model_id)
        self.retrieval_config = retrieval_config or RetrievalConfig()

        if retriever is not None:
            self.retriever = retriever
        else:
            reranker = (
                FastCrossEncoderReranker(self.retrieval_config.rerank_model)
                if self.retrieval_config.use_reranker
                else None
            )
            self.retriever = RagRetriever(
                embedder=FastEmbedder(self.retrieval_config.embed_model),
                reranker=reranker,
            )

        self.kv_store = kv_store or ChunkKVStore(
            ram_budget_bytes=self.engine_config.kv_ram_budget_bytes,
            disk_dir=self.engine_config.kv_disk_dir,
        )
        self.engine = engine or SelectivePrefillEngine(
            adapter=self.adapter,
            config=self.engine_config,
            kv_store=self.kv_store,
        )
        self.assembler = PromptAssembler(
            tokenizer=self.adapter.tokenizer,
            system_prompt=self.engine_config.system_prompt,
        )
        self.chunks: list[Chunk] = []

    def ingest_documents(
        self, docs: list[Document], prewarm_kv: bool = True
    ) -> dict[str, Any]:
        """Chunk, embed, index, and optionally precompute KV caches for documents."""
        all_chunks: list[Chunk] = []
        for doc in docs:
            all_chunks.extend(
                chunk_document(
                    doc,
                    chunk_size_chars=self.retrieval_config.chunk_size_chars,
                    overlap_chars=self.retrieval_config.chunk_overlap_chars,
                )
            )

        self.chunks = all_chunks
        embed_ms = self.retriever.index_chunks(all_chunks)

        prewarm_ms = 0.0
        if prewarm_kv and all_chunks:
            t0 = time.perf_counter()
            self.engine.precompute_prefix(
                self.assembler.prefix_tokens,
                self.assembler.prefix_hash,
                persist=True,
            )
            for chunk in all_chunks:
                c_toks = self.assembler.encode_chunk(chunk.text)
                self.engine.precompute_chunk(
                    c_toks,
                    chunk.chunk_hash,
                    self.assembler.prefix_tokens,
                    self.assembler.prefix_hash,
                    shared_prefix=self.engine_config.shared_prefix_precompute,
                    persist=True,
                )
            prewarm_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "num_docs": len(docs),
            "num_chunks": len(all_chunks),
            "embed_ms": embed_ms,
            "prewarm_ms": prewarm_ms,
        }

    def ingest_directory(self, directory: Path, prewarm_kv: bool = True) -> dict[str, Any]:
        """Load all .txt and .md files from directory sorted deterministically."""
        root = Path(directory)
        files = sorted(
            p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in {".txt", ".md"}
        )
        docs = [
            Document(
                doc_id=str(p.relative_to(root)),
                title=p.stem,
                text=p.read_text(encoding="utf-8"),
                metadata={"path": str(p)},
            )
            for p in files
        ]
        return self.ingest_documents(docs, prewarm_kv=prewarm_kv)

    def query(
        self,
        question: str,
        strategy: Strategy = Strategy.CACHE_BLEND,
        recompute_ratio: float | None = None,
        max_new_tokens: int | None = None,
        capture_kv: bool = False,
        capture_first_logits: bool = False,
    ) -> tuple[GenerationResult, PrefillResult, AssembledPrompt]:
        """Execute end-to-end retrieval + KV-cache prefill + greedy decode."""
        retrieved, embed_ms, search_ms, rerank_ms = self.retriever.retrieve(
            question,
            top_k_retrieve=self.retrieval_config.top_k_retrieve,
            top_k_final=self.retrieval_config.top_k_final,
            use_reranker=self.retrieval_config.use_reranker,
        )
        chunks = [r.chunk for r in retrieved]
        prompt = self.assembler.assemble(chunks, question)

        gen_res, prefill_res = self.engine.generate(
            prompt,
            strategy=strategy,
            max_new_tokens=max_new_tokens,
            recompute_ratio=recompute_ratio,
            capture_kv=capture_kv,
            capture_first_logits=capture_first_logits,
        )

        gen_res.timings.embed_ms = embed_ms
        gen_res.timings.search_ms = search_ms
        gen_res.timings.rerank_ms = rerank_ms
        gen_res.timings.ttft_ms = (
            embed_ms + search_ms + rerank_ms + gen_res.timings.ttft_ms
        )
        gen_res.timings.total_ms = gen_res.timings.ttft_ms + gen_res.timings.decode_ms
        gen_res.extra["retrieved_chunk_ids"] = [c.chunk_id for c in chunks]
        return gen_res, prefill_res, prompt
