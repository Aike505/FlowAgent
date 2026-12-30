"""Deterministic classification of FlowAgent failure *stage*, not inferred root causes.

This file makes no model calls and never reads benchmark Gold. A task with no
checkpoint evidence is explicitly classified as unresolved.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

_STAGE_CODES = {
    "input_mapping": "input_mapping_failure",
    "global_plan": "global_planning_failure",
    "hierarchical_compile": "dsl_compilation_failure",
    "planning": "planning_failure_unknown_phase",
}


def checkpoint_summary(checkpoints: object, limit: int = 48) -> list[dict[str, Any]]:
    """Keep stages and bounded error diagnostics, not raw prompts or full plans."""
    if not isinstance(checkpoints, list):
        return []
    output: list[dict[str, Any]] = []
    for checkpoint in checkpoints[-limit:]:
        if not isinstance(checkpoint, Mapping):
            continue
        payload = checkpoint.get("payload")
        payload = payload if isinstance(payload, Mapping) else {}
        diagnostic = payload.get("diagnostic")
        diagnostic = diagnostic if isinstance(diagnostic, Mapping) else {}
        problem = payload.get("error")
        if not problem:
            problem = diagnostic.get("reason") or diagnostic.get("error")
        entry = {
            "sequence": checkpoint.get("sequence"),
            "stage": str(checkpoint.get("stage") or "")[:100],
            "status": str(checkpoint.get("status") or "")[:30],
        }
        if problem:
            entry["error"] = str(problem)[:600]
        if entry["status"] == "error" and diagnostic:
            entry["diagnostic"] = {
                key: str(diagnostic[key])[:600]
                for key in ("category", "reason", "diagnostic", "subtask_id")
                if diagnostic.get(key)
            }
        output.append(entry)
    return output


def classify_failure(detail: object, dsl_generated: str, dsl_executable: str) -> dict[str, str]:
    """Only assert a specific stage when a saved checkpoint explicitly failed."""
    detail = detail if isinstance(detail, Mapping) else {}
    result = detail.get("result")
    result = result if isinstance(result, Mapping) else {}
    planning = detail.get("planning")
    planning = planning if isinstance(planning, Mapping) else {}
    raw_checkpoints = planning.get("checkpoints") or []
    checkpoints = checkpoint_summary(raw_checkpoints)
    detail_stage = str(detail.get("stage") or "")
    raw_error = str(result.get("error") or "")[:600]
    if dsl_generated == "N/A":
        return {"failure_type": "dsl_not_applicable", "failure_stage": "not_applicable",
                "evidence_level": "metric", "observed_error": raw_error}
    if dsl_generated == "pass":
        if dsl_executable == "fail":
            return {"failure_type": "dsl_execution_failure", "failure_stage": detail_stage or "execution",
                    "evidence_level": "metric", "observed_error": raw_error}
        return {"failure_type": "answer_incorrect_after_execution",
                "failure_stage": detail_stage or "answer",
                "evidence_level": "metric", "observed_error": raw_error}
    if dsl_generated != "fail":
        return {"failure_type": "unknown_dsl_status", "failure_stage": detail_stage or "unknown",
                "evidence_level": "unknown", "observed_error": raw_error}
    for checkpoint in reversed(checkpoints):
        if checkpoint["status"] != "error":
            continue
        stage = checkpoint["stage"]
        kind = ("local_planning_failure" if stage.startswith("local_flow:")
                else _STAGE_CODES.get(stage, "planning_failure_other_stage"))
        return {"failure_type": kind, "failure_stage": stage,
                "evidence_level": "error_checkpoint",
                "observed_error": checkpoint.get("error") or raw_error}
    if not detail:
        return {"failure_type": "dsl_generation_unknown_no_detail", "failure_stage": "unknown",
                "evidence_level": "missing_detail", "observed_error": raw_error}
    if detail_stage == "input_mapping":
        return {"failure_type": "input_mapping_failure", "failure_stage": detail_stage,
                "evidence_level": "stage_only", "observed_error": raw_error}
    return {"failure_type": "dsl_generation_unknown_root",
            "failure_stage": detail_stage or "unknown",
            "evidence_level": "stage_only", "observed_error": raw_error}
