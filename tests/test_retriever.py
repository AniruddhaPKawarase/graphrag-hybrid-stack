"""Tests for the hybrid retriever."""
from __future__ import annotations

import pytest

from graphrag_hybrid.retriever import Chunk, HybridGraphRetriever


class _StubVector:
    def __init__(self, hits: list[Chunk]) -> None:
        self._hits = hits

    async def search(self, query: str, k: int) -> list[Chunk]:
        return self._hits[:k]


class _StubBM25:
    def __init__(self, hits: list[Chunk]) -> None:
        self._hits = hits

    async def search(self, query: str, k: int) -> list[Chunk]:
        return self._hits[:k]


class _StubGraph:
    def __init__(self, hits: list[Chunk]) -> None:
        self._hits = hits

    async def traverse(self, entities: list[str], max_hops: int, limit: int) -> list[Chunk]:
        assert max_hops == 2, "retriever must cap at 2 hops"
        return self._hits[:limit]


class _StubReranker:
    def rerank(self, query: str, candidates: list[Chunk]) -> list[Chunk]:
        return sorted(candidates, key=lambda c: -c.score)


class _StubExtractor:
    def __init__(self, entities: list[str]) -> None:
        self._entities = entities

    async def extract(self, query: str) -> list[str]:
        return self._entities


@pytest.mark.asyncio
async def test_retrieve_fuses_three_streams() -> None:
    retriever = HybridGraphRetriever(
        vector=_StubVector([Chunk(id="v1", text="vector", score=0.8)]),
        bm25=_StubBM25([Chunk(id="b1", text="bm25", score=0.7)]),
        graph=_StubGraph([Chunk(id="g1", text="graph", score=0.9)]),
        reranker=_StubReranker(),
        entity_extractor=_StubExtractor(["customer"]),
    )
    results = await retriever.retrieve("question?")
    assert len(results) == 3
    assert results[0].id == "g1"  # highest score
    assert results[2].id == "b1"  # lowest score


@pytest.mark.asyncio
async def test_retrieve_dedupes_same_id() -> None:
    chunk_low = Chunk(id="x", text="x-low", score=0.3)
    chunk_high = Chunk(id="x", text="x-high", score=0.9)
    retriever = HybridGraphRetriever(
        vector=_StubVector([chunk_low]),
        bm25=_StubBM25([chunk_high]),
        graph=_StubGraph([]),
        reranker=_StubReranker(),
        entity_extractor=_StubExtractor([]),
    )
    results = await retriever.retrieve("q")
    assert len(results) == 1
    assert results[0].text == "x-high"
