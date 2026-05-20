"""
Hybrid GraphRAG retriever — three parallel streams (vector, BM25, graph 2-hop),
cross-encoder fusion, returns top-12 fused chunks.

Designed for production: every stream is async, the graph traversal is
2-hop-bounded, and the reranker is loaded once at module level.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Protocol


@dataclass(frozen=True)
class Chunk:
    """A retrieved chunk with provenance."""

    id: str
    text: str
    score: float = 0.0
    source: str = "unknown"  # "vector" | "bm25" | "graph"
    metadata: dict = field(default_factory=dict)


class VectorSearch(Protocol):
    async def search(self, query: str, k: int) -> list[Chunk]: ...


class BM25Search(Protocol):
    async def search(self, query: str, k: int) -> list[Chunk]: ...


class GraphTraversal(Protocol):
    async def traverse(self, entities: list[str], max_hops: int, limit: int) -> list[Chunk]: ...


class Reranker(Protocol):
    def rerank(self, query: str, candidates: list[Chunk]) -> list[Chunk]: ...


class EntityExtractor(Protocol):
    """Extracts named entities from a query — typically a Haiku-tier model."""

    async def extract(self, query: str) -> list[str]: ...


class HybridGraphRetriever:
    """Hybrid retriever combining vector, BM25, and graph 2-hop traversal."""

    DEFAULT_K = 12
    MAX_GRAPH_HOPS = 2

    def __init__(
        self,
        vector: VectorSearch,
        bm25: BM25Search,
        graph: GraphTraversal,
        reranker: Reranker,
        entity_extractor: EntityExtractor,
    ) -> None:
        self._vector = vector
        self._bm25 = bm25
        self._graph = graph
        self._reranker = reranker
        self._entity_extractor = entity_extractor

    async def retrieve(self, query: str, k: int = DEFAULT_K) -> list[Chunk]:
        """Retrieve top-k chunks by fusing three streams.

        Streams run in parallel; the reranker takes ~36 candidates (12 per stream)
        and produces a final top-k.
        """
        entities = await self._entity_extractor.extract(query)

        vector_task = self._vector.search(query, k=k)
        bm25_task = self._bm25.search(query, k=k)
        graph_task = self._graph.traverse(entities, max_hops=self.MAX_GRAPH_HOPS, limit=k)

        vector_hits, bm25_hits, graph_hits = await asyncio.gather(
            vector_task, bm25_task, graph_task
        )

        for hit in vector_hits:
            hit.metadata.setdefault("stream", "vector")
        for hit in bm25_hits:
            hit.metadata.setdefault("stream", "bm25")
        for hit in graph_hits:
            hit.metadata.setdefault("stream", "graph")

        candidates = self._dedupe(vector_hits + bm25_hits + graph_hits)
        ranked = self._reranker.rerank(query, candidates)
        return ranked[:k]

    @staticmethod
    def _dedupe(chunks: list[Chunk]) -> list[Chunk]:
        """Dedupe by chunk id — keep the version with the highest raw score."""
        by_id: dict[str, Chunk] = {}
        for chunk in chunks:
            existing = by_id.get(chunk.id)
            if existing is None or chunk.score > existing.score:
                by_id[chunk.id] = chunk
        return list(by_id.values())
