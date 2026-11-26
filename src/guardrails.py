"""Deterministic Pydantic schema gates & bounded retry circuit-breaker."""

from decimal import Decimal
from enum import Enum
from typing import Callable
from pydantic import BaseModel, Field, ValidationError


class GuardrailStatus(str, Enum):
    PASSED = "passed"
    TRIPPED_CIRCUIT_BREAKER = "tripped_circuit_breaker"


class FinancialClaim(BaseModel):
    principal: Decimal = Field(gt=0)
    rate_percent: Decimal = Field(ge=0, le=100)
    computed_interest: Decimal = Field(ge=0)
    source_chunk_id: str = Field(min_length=1)


class GuardrailResult(BaseModel):
    status: GuardrailStatus
    attempts: int
    payload: FinancialClaim | None = None
    failure_reasons: list[str] = Field(default_factory=list)


def verify_arithmetic_determinism(claim: FinancialClaim, tolerance: Decimal = Decimal("0.01")) -> None:
    """Rejects LLM-computed math if it diverges from exact Decimal arithmetic."""
    expected = (claim.principal * claim.rate_percent) / Decimal("100")
    if abs(claim.computed_interest - expected) > tolerance:
        raise ValueError(
            f"Arithmetic hallucination detected: got {claim.computed_interest}, expected {expected}"
        )


class BoundedGuardrailRunner:
    """Enforces N_max <= 3 bounded retries before tripping a deterministic circuit breaker."""

    def __init__(self, max_retries: int = 3) -> None:
        if not 1 <= max_retries <= 3:
            raise ValueError("max_retries must be bounded between 1 and 3")
        self.max_retries = max_retries

    def execute(self, producer: Callable[[int], str], valid_chunk_ids: set[str]) -> GuardrailResult:
        reasons: list[str] = []
        for attempt in range(1, self.max_retries + 1):
            raw_json = producer(attempt)
            try:
                claim = FinancialClaim.model_validate_json(raw_json)
                if claim.source_chunk_id not in valid_chunk_ids:
                    raise ValueError(f"Ungrounded citation: {claim.source_chunk_id}")
                verify_arithmetic_determinism(claim)
                return GuardrailResult(
                    status=GuardrailStatus.PASSED,
                    attempts=attempt,
                    payload=claim,
                    failure_reasons=reasons,
                )
            except (ValidationError, ValueError) as exc:
                reasons.append(f"attempt_{attempt}: {exc}")

        return GuardrailResult(
            status=GuardrailStatus.TRIPPED_CIRCUIT_BREAKER,
            attempts=self.max_retries,
            payload=None,
            failure_reasons=reasons,
        )
