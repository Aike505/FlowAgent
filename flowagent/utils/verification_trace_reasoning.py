import re
from typing import Any

import pandas as pd

from flowagent.utils.numeric_parsing import parse_numeric_value
from flowagent.utils.table_orientation import (
    extract_measure_value_map,
    flatten_row_values,
    infer_measure_columns,
    is_wide_measure_table,
)


NUMBER_WORDS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
}

MONTH_ALIASES = {
    "january": "january",
    "jan": "january",
    "february": "february",
    "feb": "february",
    "march": "march",
    "mar": "march",
    "april": "april",
    "apr": "april",
    "may": "may",
    "june": "june",
    "jun": "june",
    "july": "july",
    "jul": "july",
    "august": "august",
    "aug": "august",
    "september": "september",
    "sept": "september",
    "sep": "september",
    "october": "october",
    "oct": "october",
    "november": "november",
    "nov": "november",
    "december": "december",
    "dec": "december",
}


def infer_binary_prediction_from_trace(statement: str, trace: list[dict] | None) -> int | None:
    if not trace:
        return None

    statement_lower = f" {str(statement).strip().lower()} "

    for infer_fn in (
        _infer_negated_empty_result,
        _infer_exact_count_claim,
        _infer_universal_constraint_from_contradiction_set,
        _infer_multi_literal_row_support,
        _infer_repeated_target_membership,
        _infer_wide_table_measure_claim,
        _infer_numeric_difference_claim,
        _infer_ordered_rank_entity,
        _infer_latest_membership,
        _infer_extremum_entity,
        _infer_exact_filter_chain_support,
    ):
        prediction = infer_fn(statement_lower, trace)
        if prediction is not None:
            return prediction
    return None


def should_use_trace_verification(statement: str, trace: list[dict] | None, primary: Any) -> bool:
    if not trace:
        return False

    statement_lower = f" {str(statement).strip().lower()} "
    count_steps = sum(1 for entry in trace if entry.get("op_name") == "count_rows")
    final_op = trace[-1].get("op_name", "")

    if count_steps >= 2:
        return True
    if any(token in statement_lower for token in [" and ", " both ", " only ", " exactly ", " never ", " no "]):
        return True
    if final_op in {"verify_statement", "answer_value", "sort_by", "select_ordered_window", "difference_between_values"}:
        if any(
            token in statement_lower
            for token in [" latest ", " earliest ", " highest ", " lowest ", " second ", " 2nd ", " more ", " less "]
        ):
            return True
    if isinstance(primary, pd.DataFrame) and is_wide_measure_table(primary):
        return True
    return False


def build_trace_evidence(primary: Any, trace: list[dict] | None) -> str:
    lines = [f"Final scalar/result: {_format_scalar(primary)}"]
    if not trace:
        return "\n".join(lines)

    for entry in trace:
        op_name = entry.get("op_name", "")
        raw_args = entry.get("raw_args", {}) or {}
        result = entry.get("result")
        prefix = f"Step {entry.get('step_index', '?')} {op_name}:"

        if op_name in {"filter_rows", "row_lookup", "select_rows"}:
            row_count, preview = _format_dataframe(result, max_rows=3)
            lines.append(f"{prefix} condition={raw_args.get('condition')} -> rows={row_count}, preview={preview}")
        elif op_name == "count_rows":
            label = raw_args.get("new_col")
            lines.append(f"{prefix} label={label} -> {_format_scalar(_extract_scalar_from_result(result))}")
        elif op_name == "groupby_aggregate":
            row_count, preview = _format_dataframe(result, max_rows=5)
            lines.append(f"{prefix} groups={raw_args.get('group_cols')} -> rows={row_count}, preview={preview}")
        elif op_name in {"sort_by", "select_ordered_window"}:
            row_count, preview = _format_dataframe(result, max_rows=3)
            lines.append(f"{prefix} order={raw_args.get('sort_cols') or raw_args.get('order_col')} -> rows={row_count}, preview={preview}")
        elif op_name in {"answer_value", "verify_statement", "difference_between_values"}:
            lines.append(f"{prefix} value={_format_scalar(_extract_scalar_from_result(result))}")

    return "\n".join(lines)


def _infer_negated_empty_result(statement_lower: str, trace: list[dict]) -> int | None:
    if " never " not in statement_lower and " no " not in statement_lower and " not " not in statement_lower:
        return None

    for index in range(len(trace) - 1, -1, -1):
        entry = trace[index]
        if entry.get("op_name") not in {"filter_rows", "row_lookup", "select_rows"}:
            continue
        df = _extract_dataframe(entry.get("result"))
        if df is None:
            continue
        if df.empty:
            condition = str((entry.get("raw_args", {}) or {}).get("condition", ""))
            previous_df = _extract_previous_dataframe(trace, index)
            if previous_df is not None and _condition_mentions_missing_columns(condition, previous_df):
                return None
            return 1
        break
    return None


def _infer_exact_count_claim(statement_lower: str, trace: list[dict]) -> int | None:
    observed_counts = _collect_count_labels(trace)
    if not observed_counts:
        return None

    out_of_expectation = _extract_out_of_times_expectation(statement_lower)
    if out_of_expectation is not None:
        observed_values = sorted(observed_counts.values(), reverse=True)
        if len(observed_values) >= 2:
            max_count = observed_values[0]
            min_count = observed_values[1]
            expected_success, expected_total = out_of_expectation
            if max_count == expected_total and min_count == expected_success:
                return 1
            if max_count == expected_total and min_count != expected_success:
                return 0
            if min_count == expected_total and max_count == expected_success:
                return 1
            if min_count == expected_total and max_count != expected_success:
                return 0

    bucket_expectations = _extract_expected_bucket_counts(statement_lower)
    if bucket_expectations:
        matched = 0
        for bucket, expected in bucket_expectations.items():
            if bucket not in observed_counts:
                return None
            matched += 1
            if observed_counts[bucket] != expected:
                return 0
        return 1 if matched else None

    expected_count = _extract_expected_count(statement_lower)
    if expected_count is None:
        return None

    if len(observed_counts) == 1:
        observed = next(iter(observed_counts.values()))
        return 1 if observed == expected_count else 0

    if " only " in statement_lower or " exactly " in statement_lower:
        max_observed = max(observed_counts.values())
        return 1 if max_observed == expected_count else 0
    return None


def _infer_universal_constraint_from_contradiction_set(statement_lower: str, trace: list[dict]) -> int | None:
    if " every " not in statement_lower and " all " not in statement_lower:
        return None

    if not any(entry.get("op_name") == "groupby_aggregate" for entry in trace):
        return None

    for entry in reversed(trace):
        if entry.get("op_name") != "filter_rows":
            continue
        df = _extract_dataframe(entry.get("result"))
        if df is None:
            continue
        return 1 if df.empty else 0
    return None


def _infer_multi_literal_row_support(statement_lower: str, trace: list[dict]) -> int | None:
    if " and " not in statement_lower and " both " not in statement_lower:
        return None

    candidate_rows = []
    for entry in trace:
        df = _extract_dataframe(entry.get("result"))
        if df is None or df.empty or len(df) > 3:
            continue
        candidate_rows.extend(df.to_dict(orient="records"))

    if not candidate_rows:
        return None

    required_literals = _extract_significant_literals(statement_lower)
    if len(required_literals) < 2:
        return None

    for row in candidate_rows:
        row_values = flatten_row_values(row)
        matched = sum(1 for literal in required_literals if any(literal in value or value in literal for value in row_values))
        if matched >= 2:
            return 1
    return None


def _infer_repeated_target_membership(statement_lower: str, trace: list[dict]) -> int | None:
    if " both " not in statement_lower and " only " not in statement_lower:
        return None

    target_literal = _extract_target_membership_literal(statement_lower)
    if not target_literal:
        return None

    matches = 0
    for entry in trace:
        df = _extract_dataframe(entry.get("result"))
        if df is None or df.empty:
            continue
        row_values = flatten_row_values(df.iloc[0].to_dict())
        if any(target_literal in value or value in target_literal for value in row_values):
            matches += 1

    if " both " in statement_lower:
        return 1 if matches >= 2 else 0
    if " only " in statement_lower:
        counts = _collect_count_labels(trace)
        if counts:
            observed = next(iter(counts.values()))
            return 1 if observed == 1 and matches >= 1 else 0
    return None


def _infer_numeric_difference_claim(statement_lower: str, trace: list[dict]) -> int | None:
    expected = _extract_first_numeric_threshold(statement_lower)
    if expected is None:
        return None

    numeric_values: list[float] = []
    for entry in trace:
        op_name = entry.get("op_name")
        if op_name in {"difference_between_values", "answer_value", "verify_statement"}:
            scalar = _extract_scalar_from_result(entry.get("result"))
            numeric = parse_numeric_value(scalar)
            if numeric is not None:
                numeric_values.append(numeric)
        df = _extract_dataframe(entry.get("result"))
        if df is not None and len(df) == 1:
            measure_map = extract_measure_value_map(df)
            numeric_values.extend(measure_map.values())

    if not numeric_values:
        if any(token in statement_lower for token in [" outscored ", " margin ", " more than ", " less than "]):
            source_df = _find_latest_dataframe(trace, op_names={"load_table", "filter_rows", "select_rows"})
            if source_df is not None:
                measure_columns = _choose_relevant_measure_columns(source_df, statement_lower)
                if len(measure_columns) >= 2:
                    left = source_df[measure_columns[0]].map(parse_numeric_value)
                    right = source_df[measure_columns[1]].map(parse_numeric_value)
                    row_diffs = (left - right).dropna()
                    if not row_diffs.empty:
                        numeric_values.extend(abs(float(value)) for value in row_diffs.tolist())
        if not numeric_values:
            return None

    if any(abs(value - float(expected)) < 1e-9 for value in numeric_values):
        return 1

    if any(token in statement_lower for token in [" more ", " less ", " difference ", " margin "]):
        return 0
    return None


def _infer_wide_table_measure_claim(statement_lower: str, trace: list[dict]) -> int | None:
    candidate_frames: list[pd.DataFrame] = []
    for entry in trace:
        df = _extract_dataframe(entry.get("result"))
        if df is not None and not df.empty and len(df) == 1 and is_wide_measure_table(df):
            candidate_frames.append(df)

    if not candidate_frames:
        return None

    expected = _extract_first_numeric_threshold(statement_lower)
    if expected is None:
        expected = _extract_expected_count(statement_lower)

    for df in candidate_frames:
        measure_map = extract_measure_value_map(df)
        if not measure_map:
            continue

        mentioned_columns = [column for column in measure_map if column.lower() in statement_lower]
        if " both " in statement_lower and " have " in statement_lower and expected is not None:
            relevant = mentioned_columns[:2] if len(mentioned_columns) >= 2 else list(measure_map)[:2]
            if len(relevant) >= 2:
                return 1 if all(abs(measure_map[column] - float(expected)) < 1e-9 for column in relevant) else 0

        if any(token in statement_lower for token in [" more ", " less ", " fewer "]) and expected is not None:
            relevant = mentioned_columns[:2] if len(mentioned_columns) >= 2 else list(measure_map)[:2]
            if len(relevant) >= 2:
                diff = measure_map[relevant[0]] - measure_map[relevant[1]]
                if " less " in statement_lower or " fewer " in statement_lower:
                    diff = -diff
                return 1 if abs(abs(diff) - float(expected)) < 1e-9 else 0

    return None


def _infer_extremum_entity(statement_lower: str, trace: list[dict]) -> int | None:
    if not any(token in statement_lower for token in [" latest ", " earliest ", " highest ", " lowest "]):
        if " has the most " not in statement_lower and " have the most " not in statement_lower:
            return None

    sort_df = None
    ascending = None
    for entry in reversed(trace):
        if entry.get("op_name") == "top_k":
            candidate = _extract_dataframe(entry.get("result"))
            if candidate is not None and not candidate.empty:
                raw_args = entry.get("raw_args", {}) or {}
                if int(raw_args.get("k", 1)) == 1:
                    sort_df = candidate
                    ascending = raw_args.get("ascending")
                    break
    for entry in trace:
        if sort_df is not None:
            break
        if entry.get("op_name") == "sort_by":
            sort_df = _extract_dataframe(entry.get("result"))
            raw_args = entry.get("raw_args", {}) or {}
            ascending = raw_args.get("ascending")

    if sort_df is None or sort_df.empty:
        return None

    top_row = sort_df.iloc[0].to_dict()
    statement_entity = _extract_statement_entity(statement_lower)
    if not statement_entity:
        return None

    entity_values = " ".join(str(value).strip().lower() for value in top_row.values())
    if statement_entity not in entity_values:
        return 0

    if " latest " in statement_lower or " highest " in statement_lower:
        if ascending is True:
            return 0
    if " earliest " in statement_lower or " lowest " in statement_lower:
        if ascending is False:
            return 0
    return 1


def _infer_ordered_rank_entity(statement_lower: str, trace: list[dict]) -> int | None:
    if " earliest " not in statement_lower and " latest " not in statement_lower:
        return None
    if " 2nd " not in statement_lower and " second " not in statement_lower:
        return None

    window_df = _find_latest_dataframe(trace, op_names={"select_ordered_window"})
    if window_df is None or window_df.empty:
        return None

    entity = _extract_statement_entity(statement_lower)
    if not entity:
        return None

    ordinal_index = 1
    if len(window_df) <= ordinal_index:
        return None

    row_text = " ".join(str(value).strip().lower() for value in window_df.iloc[ordinal_index].tolist())
    return 1 if entity in row_text else 0


def _infer_latest_membership(statement_lower: str, trace: list[dict]) -> int | None:
    if " latest " not in statement_lower and " earliest " not in statement_lower:
        return None

    entity = _extract_statement_entity(statement_lower)
    if not entity:
        return None

    latest_subset_df = None
    overall_sorted_df = None
    for entry in trace:
        if entry.get("op_name") == "select_ordered_window":
            raw_args = entry.get("raw_args", {}) or {}
            if raw_args.get("ascending") is False or " earliest " in statement_lower:
                latest_subset_df = _extract_dataframe(entry.get("result"))
        if entry.get("op_name") == "sort_by":
            raw_args = entry.get("raw_args", {}) or {}
            if raw_args.get("ascending") is False or " earliest " in statement_lower:
                overall_sorted_df = _extract_dataframe(entry.get("result"))

    if latest_subset_df is None or latest_subset_df.empty or overall_sorted_df is None or overall_sorted_df.empty:
        return None

    overall_first = overall_sorted_df.iloc[0].to_dict()
    overall_text = " ".join(str(value).strip().lower() for value in overall_first.values())
    return 1 if entity in overall_text else 0


def _infer_exact_filter_chain_support(statement_lower: str, trace: list[dict]) -> int | None:
    filter_steps = [entry for entry in trace if entry.get("op_name") == "filter_rows"]
    if len(filter_steps) < 2:
        return None

    final_filter_df = _extract_dataframe(filter_steps[-1].get("result"))
    if final_filter_df is None:
        return None
    if final_filter_df.empty:
        return 0

    conditions = " ".join(str((entry.get("raw_args", {}) or {}).get("condition", "")).lower() for entry in filter_steps)
    quoted_values = re.findall(r"'([^']+)'|\"([^\"]+)\"", conditions)
    literals = [item.strip().lower() for pair in quoted_values for item in pair if item]
    if not literals:
        return None

    matched_literals = sum(1 for literal in literals if literal and literal in statement_lower)
    if matched_literals >= min(2, len(literals)):
        return 1
    return None


def _collect_count_labels(trace: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for entry in trace:
        if entry.get("op_name") != "count_rows":
            continue
        raw_args = entry.get("raw_args", {}) or {}
        label = _normalize_bucket_label(raw_args.get("new_col") or raw_args.get("bucket") or "")
        result_df = _extract_dataframe(entry.get("result"))
        if (not label or label == "count") and result_df is not None and len(result_df.columns) == 1:
            label = _normalize_bucket_label(result_df.columns[0])
        scalar = _extract_scalar_from_result(entry.get("result"))
        numeric = _to_int(scalar)
        if label and numeric is not None:
            counts[label] = numeric
    return counts


def _extract_expected_bucket_counts(statement_lower: str) -> dict[str, int]:
    expected: dict[str, int] = {}
    tokens = re.split(r"[\s,.;:()]+", statement_lower)
    for index, token in enumerate(tokens):
        if token not in MONTH_ALIASES:
            continue
        bucket = MONTH_ALIASES[token]
        window = tokens[max(0, index - 4): index]
        value = None
        for candidate in reversed(window):
            parsed = _parse_number_token(candidate)
            if parsed is not None:
                value = parsed
                break
        if value is not None:
            expected[bucket] = value
    return expected


def _extract_expected_count(statement_lower: str) -> int | None:
    if " both " in statement_lower:
        return 2
    for match in re.finditer(r"\b(-?\d+)\b", statement_lower):
        return int(match.group(1))
    for word, value in NUMBER_WORDS.items():
        if f" {word} " in statement_lower:
            return value
    return None


def _extract_significant_literals(statement_lower: str) -> list[str]:
    literals: list[str] = []
    for match in re.finditer(r"\b(?:january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{1,2}\b", statement_lower):
        literals.append(match.group(0).strip())
    for match in re.finditer(r"\b\d+(?:\.\d+)?\b", statement_lower):
        literals.append(match.group(0).strip())
    return list(dict.fromkeys(literals))


def _extract_target_membership_literal(statement_lower: str) -> str | None:
    for pattern in [
        r"\bfrom\s+([a-z][a-z0-9 ',-]{2,40})",
        r"\bof\s+([a-z][a-z0-9 ',-]{2,40})",
        r"\bis\s+([a-z][a-z0-9 ',-]{2,40})",
    ]:
        match = re.search(pattern, statement_lower)
        if match:
            literal = match.group(1).strip(" .,'\"")
            if literal:
                return literal
    return None


def _normalize_bucket_label(text: str) -> str:
    lowered = str(text).strip().lower().replace("-", "_").replace(" ", "_")
    for suffix in ["_game_count", "_games_count", "_games", "_count", "_losses", "_wins"]:
        if lowered.endswith(suffix):
            lowered = lowered[: -len(suffix)]
            break
    lowered = lowered.strip("_")
    return MONTH_ALIASES.get(lowered, lowered)


def _extract_statement_entity(statement_lower: str) -> str | None:
    match = re.search(r"\b([a-z][a-z0-9&' -]{1,60})\s+is\s+the\s+(?:sport|team|player|country|school|party|group)\b", statement_lower)
    if match:
        return match.group(1).strip()
    match = re.search(r"\b([a-z][a-z0-9&'()., /-]{1,80})\s+has\s+the\s+(?:most|highest|lowest)\b", statement_lower)
    if match:
        return match.group(1).strip()
    return None


def _extract_out_of_times_expectation(statement_lower: str) -> tuple[int, int] | None:
    match = re.search(r"(\d+)\s+out\s+of\s+([a-z0-9]+)\s+times", statement_lower)
    if not match:
        return None
    left = int(match.group(1))
    right_raw = match.group(2)
    if right_raw.isdigit():
        right = int(right_raw)
    else:
        right = NUMBER_WORDS.get(right_raw)
    if right is None:
        return None
    return left, right


def _extract_previous_dataframe(trace: list[dict], index: int) -> pd.DataFrame | None:
    for prev_index in range(index - 1, -1, -1):
        df = _extract_dataframe(trace[prev_index].get("result"))
        if df is not None:
            return df
    return None


def _condition_mentions_missing_columns(condition: str, df: pd.DataFrame) -> bool:
    if not condition or df is None:
        return False
    present = {str(column).strip().lower() for column in df.columns}
    mentioned = {
        match.group(1).strip().strip("`").lower()
        for match in re.finditer(r"([A-Za-z_][A-Za-z0-9_ /-]*)\s*(?:==|=|!=|>=|<=|>|<|contains)", condition)
    }
    mentioned = {item for item in mentioned if item not in {"and", "or"}}
    return any(item not in present for item in mentioned)


def _choose_relevant_measure_columns(df: pd.DataFrame, statement_lower: str) -> list[str]:
    measure_columns = infer_measure_columns(df)
    if len(measure_columns) <= 2:
        return measure_columns

    scored = []
    for column in measure_columns:
        lowered = column.lower()
        score = 0
        if lowered in statement_lower:
            score += 3
        if "point" in lowered or "score" in lowered:
            score += 2
        if "opponent" in lowered or "against" in lowered:
            score += 1
        scored.append((score, column))
    scored.sort(reverse=True)
    return [column for _, column in scored[:2]]


def _find_latest_dataframe(trace: list[dict], op_names: set[str]) -> pd.DataFrame | None:
    for entry in reversed(trace):
        if entry.get("op_name") in op_names:
            df = _extract_dataframe(entry.get("result"))
            if df is not None:
                return df
    return None


def _extract_first_numeric_threshold(statement_lower: str) -> int | None:
    match = re.search(r"(-?\d+)", statement_lower)
    if match:
        return int(match.group(1))
    return None


def _extract_scalar_from_result(result: Any) -> Any:
    if isinstance(result, dict):
        return result.get("out_1")
    return result


def _extract_dataframe(result: Any) -> pd.DataFrame | None:
    scalar = _extract_scalar_from_result(result)
    if isinstance(scalar, pd.DataFrame):
        return scalar
    return None


def _format_scalar(value: Any) -> str:
    if isinstance(value, pd.DataFrame):
        return f"DataFrame(rows={len(value)}, cols={len(value.columns)})"
    return str(value)


def _format_dataframe(result: Any, max_rows: int = 2) -> tuple[int, str]:
    df = _extract_dataframe(result)
    if df is None:
        return 0, str(_extract_scalar_from_result(result))
    preview = df.head(max_rows).to_dict(orient="records")
    return len(df), str(preview)


def _parse_number_token(token: str) -> int | None:
    cleaned = token.strip().lower()
    if cleaned.isdigit():
        return int(cleaned)
    return NUMBER_WORDS.get(cleaned)


def _to_int(value: Any) -> int | None:
    try:
        if isinstance(value, pd.DataFrame):
            if value.empty or value.shape[1] == 0:
                return None
            cell = value.iloc[0, -1]
            numeric = parse_numeric_value(cell)
            return int(numeric) if numeric is not None else None
        numeric = parse_numeric_value(value)
        return int(numeric) if numeric is not None else None
    except Exception:
        return None
