from typing import Any

from flowagent.utils.verification_trace_reasoning import (
    build_trace_evidence,
    infer_binary_prediction_from_trace,
    should_use_trace_verification,
)


def infer_tabfact_prediction_from_trace(statement: str, trace: list[dict] | None) -> int | None:
    return infer_binary_prediction_from_trace(statement, trace)


def build_tabfact_trace_evidence(primary: Any, trace: list[dict] | None) -> str:
    return build_trace_evidence(primary, trace)


__all__ = [
    "build_tabfact_trace_evidence",
    "infer_tabfact_prediction_from_trace",
    "should_use_trace_verification",
]
