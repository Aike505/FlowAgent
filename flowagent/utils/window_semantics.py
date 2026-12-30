import re
from typing import Any

from flowagent.utils.schema_grounding import normalize_column_name


WINDOW_KEYWORDS = {
    "next": ["next", "following", "immediately after", "after"],
    "previous": ["previous", "before", "immediately before"],
    "tail": ["last", "latest", "recent", "final"],
    "head": ["first", "earliest", "opening", "initial"],
    "consecutive": ["consecutive", "in a row", "back to back"],
}

ORDER_HINTS = [
    ("date", ["date", "air date", "airdate", "time"]),
    ("year", ["year", "season"]),
    ("rank", ["rank", "position", "pos", "standing"]),
    ("episode", ["episode", "series"]),
    ("round", ["round", "week"]),
]


def infer_window_semantics(
    query_text: str,
    input_columns: list[str],
    current_args: dict[str, Any] | None = None,
) -> dict[str, Any]:
    lowered = normalize_column_name(query_text)
    direction = _infer_direction(lowered)
    order_col = _select_order_column(lowered, input_columns, current_args or {})
    window_size = _extract_window_size(lowered)
    return {
        "direction": direction,
        "order_col": order_col,
        "window_size": window_size,
        "needs_global_order": direction in {"next", "previous", "tail", "head", "consecutive"},
    }


def should_treat_as_window_query(query_text: str) -> bool:
    lowered = normalize_column_name(query_text)
    return any(keyword in lowered for keywords in WINDOW_KEYWORDS.values() for keyword in keywords)


def _infer_direction(lowered_query: str) -> str | None:
    for direction, keywords in WINDOW_KEYWORDS.items():
        if any(keyword in lowered_query for keyword in keywords):
            return direction
    return None


def _extract_window_size(lowered_query: str) -> int | None:
    match = re.search(r"\b(\d+)\b", lowered_query)
    if match:
        return int(match.group(1))
    return None


def _select_order_column(lowered_query: str, input_columns: list[str], current_args: dict[str, Any]) -> str | None:
    if current_args.get("order_col") in input_columns:
        return current_args["order_col"]

    ranked: list[tuple[int, str]] = []
    for column in input_columns:
        lowered_col = normalize_column_name(column)
        score = 100
        for rank, (_, hints) in enumerate(ORDER_HINTS):
            if any(hint in lowered_col for hint in hints):
                score = min(score, rank)
        if any(token in lowered_query for token in ["next", "previous", "following", "before", "after", "latest", "earliest"]):
            if any(token in lowered_col for token in ["date", "year", "season", "month", "week", "episode", "rank", "position", "round"]):
                score = min(score, 10)
        ranked.append((score, column))

    ranked.sort(key=lambda item: (item[0], item[1]))
    if ranked and ranked[0][0] < 100:
        return ranked[0][1]
    return None
