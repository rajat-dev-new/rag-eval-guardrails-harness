# RAG Eval & Deterministic Guardrails Harness

> Production benchmarking and guardrail validation suite for hybrid retrieval (BM25 + Dense Vector), Reciprocal Rank Fusion (RRF), cross-encoder reranking, and deterministic Pydantic schema circuit-breakers.

[![Paper DOI](https://img.shields.io/badge/Zenodo%20DOI-10.5281%2Fzenodo.24407251-0ea5e9)](https://doi.org/10.5281/zenodo.24407251)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12+-3776AB?logo=python&logoColor=white)](https://python.org)
[![Tested with pytest](https://img.shields.io/badge/pytest-passing-22c55e)](https://docs.pytest.org)

## Why This Exists
Standard RAG demos stop at cosine similarity. In regulated fintech and enterprise environments, production systems fail from **silent retrieval drift**, **arithmetic hallucinations**, and **unbounded retry token spikes**. This harness implements the empirical verification patterns from [*Deterministic Multi-Agent Systems in Production*](https://doi.org/10.5281/zenodo.24407251).

## Architecture

```mermaid
flowchart LR
    Q["User Query"] --> BM25["Sparse BM25 Index"]
    Q --> VEC["Dense Vector Search"]
    BM25 --> RRF["Reciprocal Rank Fusion (RRF)"]
    VEC --> RRF
    RRF --> RR["Reranker & Context Window Gate"]
    RR --> G["Pydantic Guardrail & Arithmetic Verifier"]
    G -->|"Pass (Faithfulness >= 0.95)"| OUT["Verified Response + Telemetry"]
    G -->|"Fail (Max Retries N <= 3)"| CB["Deterministic Circuit Breaker"]
```

## Key Components
- `src/hybrid_retriever.py` — Deterministic BM25 + Cosine Vector fusion via Reciprocal Rank Fusion (`k=60`) with sub-150ms latency tracking.
- `src/guardrails.py` — Bounded retry state-machine (`N_max <= 3`), Pydantic v2 schema enforcement, and exact arithmetic discrepancy detection.
- `src/evaluator.py` — Context Recall, Faithfulness, Hallucination Rate, and Token Cost benchmark runner.
- `tests/test_harness.py` — Full unit test suite validating RRF ranking determinism, circuit-breaker trip conditions, and hallucination rejection.

## Quickstart

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -v
```
