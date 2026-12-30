from __future__ import annotations

from typing import Any


ENTITY_HINTS = ["title", "role", "track", "party", "club", "league", "event", "name", "show", "team", "player", "character", "film", "winner"]
DATE_HINTS = ["date", "year", "season", "time", "released", "air", "month"]
NUMERIC_HINTS = ["bpm", "seat", "vote", "count", "total", "damage", "attendance", "score", "%", "position", "rank", "prize"]


def validate_answer_generation_semantics(query_lower: str, ops: list[dict[str, Any]]) -> list[dict[str, str]]:
    if not ops:
        return []

    final_op = ops[-1]
    final_name = final_op.get("name")
    if final_name not in {"generate_text_answer", "answer_list", "answer_value"}:
        return []

    args = final_op.get("args", {}) or {}
    columns = _extract_columns(args)
    lowered_columns = [str(column).lower() for column in columns]
    errors: list[dict[str, str]] = []

    if final_name == "generate_text_answer":
        if _needs_entity_and_date(query_lower):
            if not _has_any_hint(lowered_columns, ENTITY_HINTS) or not _has_any_hint(lowered_columns, DATE_HINTS):
                errors.append(
                    _make_error(
                        "ANSWER_EVIDENCE_MISMATCH",
                        "final generate_text_answer",
                        "The final generation step does not preserve both an entity-like column and a date/time-like column required by the question.",
                        "Questions such as 'what and when', 'where and when', or first-role questions require both semantic slots in the final evidence table.",
                        "The DSL can execute but generate underspecified text because the needed evidence columns are already lost.",
                    )
                )

        if _needs_entity_and_numeric(query_lower):
            if not _has_any_hint(lowered_columns, ENTITY_HINTS) or not _has_any_hint(lowered_columns, NUMERIC_HINTS):
                errors.append(
                    _make_error(
                        "ANSWER_EVIDENCE_MISMATCH",
                        "final generate_text_answer",
                        "The final generation step does not preserve both the entity column and the numeric/extremum evidence required by the question.",
                        "Lowest/highest, winner/runner-up, damage, seats, or vote-difference questions need both identity and value evidence.",
                        "The DSL may verbalize a partial result or hallucinate missing values.",
                    )
                )

    if final_name == "answer_value" and _needs_entity(query_lower):
        target = str(args.get("col", "")).lower()
        if target and not any(token in target for token in ENTITY_HINTS):
            errors.append(
                _make_error(
                    "ANSWER_EVIDENCE_MISMATCH",
                    "final answer_value",
                    "The final scalar answer column does not look like an entity column even though the question asks for an entity.",
                    "Who/which questions should terminate on an entity-bearing column rather than a numeric or administrative field.",
                    "The final answer may return a metric instead of the requested entity.",
                )
            )

    return errors


def _extract_columns(args: dict[str, Any]) -> list[str]:
    columns = args.get("columns")
    if isinstance(columns, list):
        return [str(column) for column in columns]
    col = args.get("col")
    if isinstance(col, str):
        return [col]
    return []


def _needs_entity_and_date(query_lower: str) -> bool:
    return any(
        phrase in query_lower
        for phrase in [
            " what and when ",
            " where and when ",
            " who and when ",
            " first two roles ",
            " first role ",
            " released ",
            " start his career ",
            " start her career ",
        ]
    )


def _needs_entity_and_numeric(query_lower: str) -> bool:
    return any(
        phrase in query_lower
        for phrase in [
            " lowest ",
            " highest ",
            " minimum ",
            " maximum ",
            " winner ",
            " second place ",
            " how much ",
            " how many votes ",
            " overall damage ",
            " seats ",
            " bpm ",
        ]
    )


def _needs_entity(query_lower: str) -> bool:
    return any(token in query_lower for token in [" who ", " which ", " what team ", " what club ", " what track ", " what show "])


def _has_any_hint(columns: list[str], hints: list[str]) -> bool:
    return any(any(hint in column for hint in hints) for column in columns)


def _make_error(error_type: str, location: str, description: str, why: str, risk: str) -> dict[str, str]:
    return {
        "type": error_type,
        "location": location,
        "description": description,
        "why_it_is_wrong": why,
        "runtime_risk": risk,
    }
