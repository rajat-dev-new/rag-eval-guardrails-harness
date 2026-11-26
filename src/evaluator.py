"""Evaluation metrics for retrieval recall, arithmetic accuracy, and token cost."""

from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class EvalSample:
    sample_id: str
    expected_chunk_id: str
    retrieved_chunk_ids: Sequence[str]
    guardrail_passed: bool
    tokens_used: int


@dataclass(frozen=True)
class EvalSummary:
    total_samples: int
    recall_at_k: float
    guardrail_pass_rate: float
    avg_tokens_per_query: float


def evaluate_benchmark(samples: Sequence[EvalSample]) -> EvalSummary:
    if not samples:
        return EvalSummary(0, 0.0, 0.0, 0.0)

    hits = sum(1 for s in samples if s.expected_chunk_id in s.retrieved_chunk_ids)
    passed = sum(1 for s in samples if s.guardrail_passed)
    total_tokens = sum(s.tokens_used for s in samples)
    n = len(samples)

    return EvalSummary(
        total_samples=n,
        recall_at_k=round(hits / n, 4),
        guardrail_pass_rate=round(passed / n, 4),
        avg_tokens_per_query=round(total_tokens / n, 2),
    )
