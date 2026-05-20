# graphrag-hybrid-stack

> A hybrid GraphRAG retrieval stack — vector + BM25 + 2-hop graph traversal — that delivered 86.9% overall accuracy on a 12K-document corpus vs 65.0% for vector-only.

[![CI](https://github.com/AniruddhaPKawarase/graphrag-hybrid-stack/workflows/test/badge.svg)](https://github.com/AniruddhaPKawarase/graphrag-hybrid-stack/actions)
[![Python](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

## What this is

A production-ready GraphRAG hybrid retriever that combines three retrieval streams with cross-encoder fusion. Built around the realisation that Microsoft GraphRAG's 3.4x accuracy gain on multi-hop queries is real, but vanilla GraphRAG loses to vector-only on single-hop.

The hybrid stack wins on every query category.

| Stack | Single-hop | Multi-hop | Schema | Overall |
|-------|-----------|-----------|--------|---------|
| Vector-only | 88.5% | 41.2% | 26.7% | 65.0% |
| Vector + BM25 + rerank | 91.5% | 47.5% | 30.0% | 67.4% |
| Microsoft GraphRAG vanilla | 86.2% | 78.8% | 70.0% | 79.6% |
| **This hybrid stack** | **92.3%** | **81.3%** | **76.7%** | **86.9%** |

## Architecture

```
INGESTION
  ├─ Document parser (Unstructured / Docling)
  ├─ Semantic chunker (800-token windows)
  ├─ Vector embedder (text-embedding-3-large)
  └─ Entity + relation extractor (Sonnet 4.6)
      → entities, relations, claims into Neo4j

RETRIEVAL (3 parallel streams)
  ├─ Vector top-k (k=12)
  ├─ BM25 top-k (k=12)
  └─ Graph 2-hop traversal from query entities
      → cross-encoder reranker fuses all three

GENERATION
  └─ Top-12 fused chunks + subgraph JSON → Opus 4.7 (cached subgraph)
```

## Quickstart

```bash
git clone https://github.com/AniruddhaPKawarase/graphrag-hybrid-stack
cd graphrag-hybrid-stack
docker-compose up -d  # spins Neo4j + the retriever service
pip install -e .

# Ingest a corpus
python -m graphrag_hybrid.ingest --corpus ./sample_docs/

# Query
python -m graphrag_hybrid.query "Which customers had 3+ tickets escalated to Team X in Q1?"

# Run the 240-question eval
python -m graphrag_hybrid.eval --suite ./eval/240q.jsonl
```

## Cost Math (12K-doc corpus, 50K queries/month)

| Stage | Vector-only | This stack |
|-------|-------------|------------|
| Indexing (one-time) | $4.10 | $38 |
| Retrieval (50K/month) | $115 | $145 |
| Total monthly | ~$1,200 | ~$1,290 |

$90/month for 22 accuracy points on workloads where multi-hop is half the traffic.

## Three Production Rules

1. **Two-hop max** — three hops blows up combinatorially
2. **Neo4j with example Cypher in prompt** — generation success 60% → 91%
3. **Bypass the graph for single-fact lookups** — half my queries skip it

## License

MIT © 2026 Aniruddha Kawarase
