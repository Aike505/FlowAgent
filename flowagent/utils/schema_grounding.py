import re
from difflib import SequenceMatcher
from typing import Any, Iterable


SCHEMA_TAGS = {
    "time": ["time", "duration", "elapsed", "minutes", "seconds", "hours"],
    "date": ["date", "year", "season", "month", "week", "episode", "round"],
    "rank": ["rank", "position", "pos", "standing", "order"],
    "count": ["count", "total", "sum", "number", "attendance", "points", "score", "beds"],
    "entity": ["name", "title", "label", "identifier", "id", "key", "code"],
}


def normalize_column_name(name: Any) -> str:
    text = str(name)
    text = re.sub(r"(\\+n|\n)+", " ", text)
    text = text.replace("½", " 1/2 ").replace("¼", " 1/4 ").replace("¾", " 3/4 ")
    text = text.replace("/", " / ")
    text = re.sub(r"[\[\]\(\)\{\}]", " ", text)
    text = text.replace("_", " ")
    text = re.sub(r"[^0-9a-zA-Z/%.+ -]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text


def flatten_text(text: Any) -> str:
    normalized = normalize_column_name(text)
    return re.sub(r"[^0-9a-z]+", "", normalized)


def generate_column_aliases(name: Any) -> list[str]:
    raw = str(name)
    normalized = normalize_column_name(raw)
    aliases = {normalized, flatten_text(raw)}

    no_units = re.sub(r"\[[^\]]+\]", " ", raw)
    no_units = re.sub(r"\([^)]+\)", " ", no_units)
    aliases.add(normalize_column_name(no_units))
    aliases.add(flatten_text(no_units))

    tokens = [token for token in re.split(r"[^0-9a-zA-Z]+", normalized) if token]
    if tokens:
        aliases.add(" ".join(tokens))
        if len(tokens) > 1:
            aliases.add(" ".join(tokens[:2]))
            aliases.add(" ".join(tokens[-2:]))

    return [alias for alias in aliases if alias]


def infer_schema_tags(name: Any) -> list[str]:
    lowered = normalize_column_name(name)
    tags: list[str] = []
    for tag, hints in SCHEMA_TAGS.items():
        if any(hint in lowered for hint in hints):
            tags.append(tag)
    return tags


def build_schema_ir(columns: Iterable[Any]) -> list[dict[str, Any]]:
    ir: list[dict[str, Any]] = []
    for column in columns:
        ir.append(
            {
                "raw_name": str(column),
                "normalized_name": normalize_column_name(column),
                "flattened_name": flatten_text(column),
                "aliases": generate_column_aliases(column),
                "semantic_tags": infer_schema_tags(column),
            }
        )
    return ir


def infer_query_tags(query_text: str) -> list[str]:
    lowered = normalize_column_name(query_text)
    tags: list[str] = []
    for tag, hints in SCHEMA_TAGS.items():
        if any(hint in lowered for hint in hints):
            tags.append(tag)
    return tags


def resolve_requested_column(
    requested: Any,
    available_columns: Iterable[Any],
    query_text: str = "",
    preferred_tags: list[str] | None = None,
) -> str | None:
    if requested is None:
        return None

    requested_text = str(requested)
    columns = [str(column) for column in available_columns]
    if requested_text in columns:
        return requested_text

    if not columns:
        return None

    requested_norm = normalize_column_name(requested_text)
    requested_flat = flatten_text(requested_text)
    query_tags = set(preferred_tags or infer_query_tags(query_text))

    best_column = None
    best_score = float("-inf")
    for column in columns:
        score = _column_match_score(
            requested_text=requested_text,
            requested_norm=requested_norm,
            requested_flat=requested_flat,
            candidate=column,
            query_tags=query_tags,
        )
        if score > best_score:
            best_score = score
            best_column = column

    if best_score < 0.45:
        return None
    return best_column


def resolve_requested_columns(
    requested_columns: Iterable[Any],
    available_columns: Iterable[Any],
    query_text: str = "",
    preferred_tags: list[str] | None = None,
) -> list[str]:
    columns = [str(column) for column in available_columns]
    resolved: list[str] = []
    for requested in requested_columns:
        candidate = resolve_requested_column(
            requested=requested,
            available_columns=columns,
            query_text=query_text,
            preferred_tags=preferred_tags,
        )
        if candidate is not None and candidate not in resolved:
            resolved.append(candidate)
    return resolved


def extract_missing_column_names(error_message: str) -> list[str]:
    patterns = [
        r"Columns not found in DataFrame: \[(.*?)\]",
        r"Columns not found: \[(.*?)\]",
        r"Column not found: ([^\n]+)$",
    ]
    for pattern in patterns:
        match = re.search(pattern, error_message)
        if not match:
            continue
        payload = match.group(1).strip()
        if payload.startswith("[") and payload.endswith("]"):
            payload = payload[1:-1]
        parts = [item.strip().strip("'").strip('"') for item in payload.split(",")]
        return [part for part in parts if part]
    return []


def _column_match_score(
    requested_text: str,
    requested_norm: str,
    requested_flat: str,
    candidate: str,
    query_tags: set[str],
) -> float:
    candidate_norm = normalize_column_name(candidate)
    candidate_flat = flatten_text(candidate)

    if requested_norm == candidate_norm or requested_flat == candidate_flat:
        score = 1.0
    else:
        score = SequenceMatcher(None, requested_norm, candidate_norm).ratio()
        if requested_flat and candidate_flat:
            score = max(score, SequenceMatcher(None, requested_flat, candidate_flat).ratio())

    requested_tokens = set(token for token in requested_norm.split() if token)
    candidate_tokens = set(token for token in candidate_norm.split() if token)
    if requested_tokens and candidate_tokens:
        overlap = len(requested_tokens & candidate_tokens) / len(requested_tokens | candidate_tokens)
        score = max(score, overlap)

    candidate_tags = set(infer_schema_tags(candidate))
    if query_tags and candidate_tags & query_tags:
        score += 0.08

    if any(alias == requested_norm or alias == requested_flat for alias in generate_column_aliases(candidate)):
        score += 0.12

    if requested_text.isdigit() and requested_text in candidate:
        score += 0.05

    return score
