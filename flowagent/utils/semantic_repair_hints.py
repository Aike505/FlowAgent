from typing import Any, Dict, List


def build_semantic_repair_feedback(validation_result: Dict[str, Any]) -> str:
    errors = validation_result.get("errors", []) or []
    hint_lines: List[str] = []

    for error in errors:
        error_type = str(error.get("type", ""))
        description = str(error.get("description", "")).lower()

        if error_type == "OPERATOR_MISUSE" and "correlation_matrix" in description:
            hint_lines.append(
                "- Replace correlation-style analysis with task-aligned operations such as filtering, counting, ranking, aggregation, or numeric difference."
            )
        if error_type == "MISSING_STEP" and "multiple branch results" in description:
            hint_lines.append(
                "- Preserve every required branch and merge branch evidence before the terminal verification step."
            )
        if error_type == "SEMANTIC_MISMATCH" and "comparison direction" in description:
            hint_lines.append(
                "- Keep the original comparison direction from the query when generating the final verification statement."
            )
        if error_type == "MISSING_STEP" and "order-aware semantics" in description:
            hint_lines.append(
                "- Add an explicit ordering operator before the terminal answer step for latest, earliest, next, after, before, or last queries."
            )

    suggestion = validation_result.get("dsl_correction_suggestion")
    if suggestion:
        hint_lines.append("Suggested semantic repair:")
        hint_lines.append(str(suggestion))

    return "\n".join(dict.fromkeys(hint_lines))
