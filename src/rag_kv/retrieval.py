"""Document chunking, dense embeddings, vector search, and cross-encoder reranking."""

from __future__ import annotations

import hashlib
import re
import time
from typing import Protocol

import numpy as np

from rag_kv.types import Chunk, Document, RetrievedChunk


class Embedder(Protocol):
    """Protocol for dense text embedders."""

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return L2-normalized float32 embeddings of shape [len(texts), dim]."""
        ...


class Reranker(Protocol):
    """Protocol for cross-encoder rerankers."""

    def rerank(self, query: str, documents: list[str]) -> list[float]:
        """Return relevance scores aligned with input documents."""
        ...


class FastEmbedder:
    """ONNX-backed dense text embedder using fastembed."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        self.model_name = model_name
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is None:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(model_name=self.model_name)

    def warmup(self) -> None:
        self._ensure_loaded()
        _ = self.embed(["warmup query"])

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        self._ensure_loaded()
        vecs = np.asarray(list(self._model.embed(texts)), dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-12)
        return vecs / norms


class HashEmbedder:
    """Deterministic offline feature-hashing embedder for fast unit tests."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            tokens = re.findall(r"[a-z0-9]+", text.lower())
            features = list(tokens) + [
                f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)
            ]
            for feat in features:
                digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
                val = int.from_bytes(digest, "little")
                bucket = val % self.dim
                sign = 1.0 if ((val >> 63) & 1) == 0 else -1.0
                out[row_idx, bucket] += sign
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-12)
        return out / norms


class FastCrossEncoderReranker:
    """ONNX-backed cross-encoder reranker using fastembed."""

    def __init__(self, model_name: str = "Xenova/ms-marco-MiniLM-L-6-v2") -> None:
        self.model_name = model_name
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is None:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            self._model = TextCrossEncoder(model_name=self.model_name)

    def warmup(self) -> None:
        self._ensure_loaded()
        _ = self.rerank("warmup", ["warmup document"])

    def rerank(self, query: str, documents: list[str]) -> list[float]:
        if not documents:
            return []
        self._ensure_loaded()
        return [float(s) for s in self._model.rerank(query, documents)]


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def chunk_document(
    doc: Document,
    chunk_size_chars: int = 1200,
    overlap_chars: int = 150,
) -> list[Chunk]:
    """Deterministically split a Document into overlapping character-bounded chunks."""
    text = doc.text.strip()
    if not text:
        return []

    if len(text) <= chunk_size_chars:
        return [
            Chunk(
                chunk_id=f"{doc.doc_id}#c0",
                doc_id=doc.doc_id,
                text=text,
                chunk_hash=_hash_text(text),
                chunk_index=0,
                metadata=dict(doc.metadata),
            )
        ]

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    units: list[str] = []
    for para in paragraphs:
        if len(para) <= chunk_size_chars:
            units.append(para)
        else:
            # Split oversized paragraphs on sentence boundaries
            sentences = re.split(r"(?<=[.!?])\s+", para)
            for sent in sentences:
                if len(sent) <= chunk_size_chars:
                    units.append(sent)
                else:
                    step = max(1, chunk_size_chars - overlap_chars)
                    for i in range(0, len(sent), step):
                        units.append(sent[i : i + chunk_size_chars])

    chunks: list[Chunk] = []
    buf: list[str] = []
    buf_len = 0

    def _flush(parts: list[str], idx: int) -> Chunk:
        joined = "\n\n".join(parts).strip()
        return Chunk(
            chunk_id=f"{doc.doc_id}#c{idx}",
            doc_id=doc.doc_id,
            text=joined,
            chunk_hash=_hash_text(joined),
            chunk_index=idx,
            metadata=dict(doc.metadata),
        )

    for unit in units:
        add_len = len(unit) + (2 if buf else 0)
        if buf and buf_len + add_len > chunk_size_chars:
            chunks.append(_flush(buf, len(chunks)))
            # Carry trailing overlap units
            overlap_buf: list[str] = []
            overlap_len = 0
            for prev in reversed(buf):
                if overlap_len + len(prev) <= overlap_chars or not overlap_buf:
                    if overlap_len + len(prev) <= chunk_size_chars // 2:
                        overlap_buf.insert(0, prev)
                        overlap_len += len(prev) + 2
                else:
                    break
            buf = overlap_buf
            buf_len = sum(len(x) for x in buf) + max(0, 2 * (len(buf) - 1))

        buf.append(unit)
        buf_len += len(unit) + (2 if len(buf) > 1 else 0)

    if buf:
        chunks.append(_flush(buf, len(chunks)))

    return chunks


class VectorIndex:
    """In-memory L2-normalized cosine similarity vector index."""

    def __init__(self) -> None:
        self.chunks: list[Chunk] = []
        self._matrix: np.ndarray | None = None

    def clear(self) -> None:
        self.chunks.clear()
        self._matrix = None

    def add_chunks(self, chunks: list[Chunk], embeddings: np.ndarray) -> None:
        if not chunks:
            return
        emb = np.asarray(embeddings, dtype=np.float32)
        if emb.ndim != 2 or emb.shape[0] != len(chunks):
            raise ValueError("Embeddings shape must match number of chunks.")
        self.chunks.extend(chunks)
        if self._matrix is None:
            self._matrix = emb
        else:
            self._matrix = np.vstack([self._matrix, emb])

    def search(self, query_embedding: np.ndarray, top_k: int) -> list[tuple[Chunk, float]]:
        if self._matrix is None or not self.chunks:
            return []
        q = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
        scores = self._matrix @ q
        k = min(top_k, len(self.chunks))
        top_idx = np.argpartition(-scores, k - 1)[:k]
        top_idx = top_idx[np.argsort(-scores[top_idx])]
        return [(self.chunks[int(i)], float(scores[int(i)])) for i in top_idx]


class RagRetriever:
    """End-to-end dense vector retriever + optional cross-encoder reranker."""

    def __init__(
        self,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        self.embedder: Embedder = embedder or FastEmbedder()
        self.reranker: Reranker | None = reranker
        self.index = VectorIndex()

    def index_chunks(self, chunks: list[Chunk]) -> float:
        """Embed and index chunks, returning embedding latency in ms."""
        self.index.clear()
        if not chunks:
            return 0.0
        t0 = time.perf_counter()
        embs = self.embedder.embed([c.text for c in chunks])
        embed_ms = (time.perf_counter() - t0) * 1000.0
        self.index.add_chunks(chunks, embs)
        return embed_ms

    def retrieve(
        self,
        query: str,
        top_k_retrieve: int = 12,
        top_k_final: int = 6,
        use_reranker: bool = True,
    ) -> tuple[list[RetrievedChunk], float, float, float]:
        """Retrieve top chunks and return (chunks, embed_ms, search_ms, rerank_ms)."""
        t_emb0 = time.perf_counter()
        q_vec = self.embedder.embed([query])[0]
        embed_ms = (time.perf_counter() - t_emb0) * 1000.0

        t_search0 = time.perf_counter()
        candidates = self.index.search(q_vec, top_k=top_k_retrieve)
        search_ms = (time.perf_counter() - t_search0) * 1000.0

        rerank_ms = 0.0
        if use_reranker and self.reranker is not None and candidates:
            t_rr0 = time.perf_counter()
            scores = self.reranker.rerank(query, [c.text for c, _ in candidates])
            rerank_ms = (time.perf_counter() - t_rr0) * 1000.0
            rescored = [
                RetrievedChunk(chunk=chunk, dense_score=d_score, rerank_score=r_score)
                for (chunk, d_score), r_score in zip(candidates, scores)
            ]
            rescored.sort(
                key=lambda item: (
                    -(item.rerank_score if item.rerank_score is not None else item.dense_score),
                    -item.dense_score,
                )
            )
            return rescored[:top_k_final], embed_ms, search_ms, rerank_ms

        results = [
            RetrievedChunk(chunk=chunk, dense_score=d_score)
            for chunk, d_score in candidates[:top_k_final]
        ]
        return results, embed_ms, search_ms, rerank_ms
