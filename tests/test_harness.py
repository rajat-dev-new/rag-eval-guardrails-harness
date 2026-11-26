import json
from src.evaluator import EvalSample, evaluate_benchmark
from src.guardrails import BoundedGuardrailRunner, GuardrailStatus
from src.hybrid_retriever import DocumentChunk, HybridRetriever


def test_hybrid_rrf_ranks_exact_match_first() -> None:
    chunks = [
        DocumentChunk("c1", "Swedish fintech fee transparency policy", (0.9, 0.1, 0.0), {"src": "policy"}),
        DocumentChunk("c2", "General cloud deployment notes", (0.1, 0.9, 0.0), {"src": "infra"}),
        DocumentChunk("c3", "Fintech regulatory compliance reporting", (0.7, 0.2, 0.1), {"src": "reg"}),
    ]
    retriever = HybridRetriever(chunks)
    results, latency_ms = retriever.search("fintech fee policy", (0.95, 0.05, 0.0), top_k=2)

    assert len(results) == 2
    assert results[0].chunk.chunk_id == "c1"
    assert latency_ms < 150.0


def test_guardrail_rejects_arithmetic_hallucination_and_trips_circuit_breaker() -> None:
    runner = BoundedGuardrailRunner(max_retries=3)

    def bad_llm(_attempt: int) -> str:
        return json.dumps({
            "principal": "1000.00",
            "rate_percent": "5.0",
            "computed_interest": "99.00",  # Wrong math (expected 50.00)
            "source_chunk_id": "c1",
        })

    result = runner.execute(bad_llm, valid_chunk_ids={"c1"})
    assert result.status == GuardrailStatus.TRIPPED_CIRCUIT_BREAKER
    assert result.attempts == 3
    assert result.payload is None
    assert len(result.failure_reasons) == 3


def test_guardrail_recovers_within_bounded_retries() -> None:
    runner = BoundedGuardrailRunner(max_retries=3)

    def recovering_llm(attempt: int) -> str:
        if attempt == 1:
            return json.dumps({
                "principal": "1000.00",
                "rate_percent": "5.0",
                "computed_interest": "50.00",
                "source_chunk_id": "hallucinated_id",
            })
        return json.dumps({
            "principal": "1000.00",
            "rate_percent": "5.0",
            "computed_interest": "50.00",
            "source_chunk_id": "c1",
        })

    result = runner.execute(recovering_llm, valid_chunk_ids={"c1"})
    assert result.status == GuardrailStatus.PASSED
    assert result.attempts == 2
    assert result.payload is not None


def test_benchmark_summary_metrics() -> None:
    summary = evaluate_benchmark([
        EvalSample("s1", "c1", ["c1", "c2"], True, 400),
        EvalSample("s2", "c3", ["c2", "c1"], False, 600),
    ])
    assert summary.recall_at_k == 0.5
    assert summary.guardrail_pass_rate == 0.5
    assert summary.avg_tokens_per_query == 500.0
