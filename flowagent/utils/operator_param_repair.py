from __future__ import annotations

from typing import Any


def repair_missing_required_args(op_name: str, args: dict[str, Any]) -> bool:
    repaired = False

    if op_name == "top_k" and "sort_col" not in args:
        for candidate in _iter_scalar_candidates(args):
            if candidate:
                args["sort_col"] = candidate
                repaired = True
                break
        if "sort_col" in args and "order_col" in args:
            # ``order_col`` is a legacy alias, not a valid top_k Card field.
            args.pop("order_col", None)
            repaired = True

    if op_name == "difference_between_values":
        if "left" not in args and "df" in args:
            args["left"] = args["df"]
            repaired = True
        if "right" not in args and "df" in args:
            args["right"] = args["df"]
            repaired = True

        if "left_col" not in args:
            candidate = _first_column_candidate(args)
            if candidate:
                args["left_col"] = candidate
                repaired = True
        if "right_col" not in args:
            candidate = _first_column_candidate(args)
            if candidate:
                args["right_col"] = candidate
                repaired = True

    if op_name == "select_rows" and "row_index" not in args:
        args["row_index"] = 0
        repaired = True

    if op_name == "row_lookup" and "condition" not in args:
        if "match_condition" in args:
            args["condition"] = args["match_condition"]
        else:
            args["condition"] = None
        repaired = True

    return repaired


def _iter_scalar_candidates(args: dict[str, Any]) -> list[str]:
    candidates: list[str] = []
    for key in ["sort_cols", "columns", "fields", "group_cols"]:
        value = args.get(key)
        if isinstance(value, list):
            for item in value:
                if isinstance(item, str):
                    candidates.append(item)
    for key in ["order_col", "col", "left_col", "right_col"]:
        value = args.get(key)
        if isinstance(value, str):
            candidates.append(value)
    return candidates


def _first_column_candidate(args: dict[str, Any]) -> str | None:
    for candidate in _iter_scalar_candidates(args):
        if candidate:
            return candidate
    return None
