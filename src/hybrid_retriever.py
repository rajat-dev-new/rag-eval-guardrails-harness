"""Hybrid sparse (BM25-style) + dense retrieval with Reciprocal Rank Fusion."""

from dataclasses import dataclass
import math
import re
import time
from typing import Sequence


@dataclass(frozen=True)
class DocumentChunk:
    chunk_id: str
    text: str
    embedding: tuple[float, ...]
    metadata: dict[str, str]


@dataclass(frozen=True)
class RankedResult:
    chunk: DocumentChunk
    rrf_score: float
    bm25_rank: int
    dense_rank: int


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class HybridRetriever:
    """Combines lexical token overlap and dense cosine similarity using RRF."""

    def __init__(self, chunks: Sequence[DocumentChunk], rrf_k: int = 60) -> None:
        self._chunks = list(chunks)
        self._rrf_k = rrf_k

    def search(
        self,
        query: str,
        query_embedding: Sequence[float],
        top_k: int = 3,
    ) -> tuple[list[RankedResult], float]:
        start = time.perf_counter()
        query_tokens = set(_tokenize(query))

        lexical_scores: list[tuple[str, float]] = []
        dense_scores: list[tuple[str, float]] = []
        chunk_map = {c.chunk_id: c for c in self._chunks}

        for chunk in self._chunks:
            doc_tokens = _tokenize(chunk.text)
            overlap = sum(1 for t in doc_tokens if t in query_tokens)
            lexical_score = overlap / math.sqrt(len(doc_tokens) + 1)
            lexical_scores.append((chunk.chunk_id, lexical_score))

            dense_score = _cosine_similarity(query_embedding, chunk.embedding)
            dense_scores.append((chunk.chunk_id, dense_score))

        lexical_sorted = sorted(lexical_scores, key=lambda x: (-x[1], x[0]))
        dense_sorted = sorted(dense_scores, key=lambda x: (-x[1], x[0]))

        bm25_ranks = {cid: idx + 1 for idx, (cid, _) in enumerate(lexical_sorted)}
        dense_ranks = {cid: idx + 1 for idx, (cid, _) in enumerate(dense_sorted)}

        fused: list[RankedResult] = []
        for cid, chunk in chunk_map.items():
            r_bm25 = bm25_ranks[cid]
            r_dense = dense_ranks[cid]
            score = (1.0 / (self._rrf_k + r_bm25)) + (1.0 / (self._rrf_k + r_dense))
            fused.append(
                RankedResult(
                    chunk=chunk,
                    rrf_score=round(score, 6),
                    bm25_rank=r_bm25,
                    dense_rank=r_dense,
                )
            )

        fused.sort(key=lambda r: (-r.rrf_score, r.chunk.chunk_id))
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 3)
        return fused[:top_k], elapsed_ms
