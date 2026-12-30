from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence


_STOP_WORDS = {
    "a", "an", "and", "as", "at", "be", "by", "data", "for", "from",
    "in", "into", "is", "it", "of", "on", "or", "output", "result", "row",
    "rows", "table", "the", "to", "using", "with",
}

_ACTION_GROUPS = (
    frozenset({"aggregate", "aggregating", "group", "grouped", "sum", "count", "average"}),
    frozenset({"sort", "sorted", "order", "ordered", "rank", "ranking"}),
    frozenset({"join", "joined", "match", "matched", "merge"}),
    frozenset({"filter", "filtered", "keep", "retain", "exclude", "include"}),
    frozenset({"format", "formatted", "parse", "parsed"}),
    frozenset({"derive", "derived", "create", "created", "calculate", "computed"}),
)


def _actions(value: str) -> set[int]:
    words = set(re.findall(r"[a-z]+", str(value).lower()))
    return {index for index, group in enumerate(_ACTION_GROUPS) if words & group}


def normalized_name(value: str) -> str:
    """Return a case/punctuation-insensitive public field identifier."""
    return re.sub(r"[^a-z0-9]+", "", str(value).lower())


def _tokens(value: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-z0-9]+", str(value).lower())
        if len(token) > 1 and token not in _STOP_WORDS
    }


def select_public_contract_clauses(
    goal: str,
    instruction: str,
    covered_requirements: Sequence[str] = (),
    *,
    limit: int = 18,
) -> tuple[str, ...]:
    """Select local clauses only from public text using lexical provenance.

    This is deliberately domain-agnostic.  It never knows benchmark ids, field
    aliases, example values, or Gold.  Requirement descriptions covered by the
    subtask are authoritative; matching instruction lines only restore details
    that the normalizer may have compressed (formulas, labels and formats).
    """
    explicit = tuple(
        dict.fromkeys(str(item).strip() for item in covered_requirements if str(item).strip())
    )
    if explicit:
        # The global planner already attached these requirement descriptions to
        # this subtask.  Treat that provenance as authoritative and never pull
        # sibling clauses merely because they reuse the same columns.
        return explicit[:limit]

    authority = str(goal)
    authority_tokens = _tokens(authority)
    authority_actions = _actions(authority)
    if not authority_tokens:
        return tuple(dict.fromkeys(str(item).strip() for item in covered_requirements if str(item).strip()))

    lines = [line.strip() for line in str(instruction).splitlines() if line.strip()]
    selected: list[str] = []
    parent_selected = False
    for raw in lines:
        clean = re.sub(r"^(?:[-*]+|\d+[.)])\s*", "", raw).strip()
        if not clean:
            parent_selected = False
            continue
        line_tokens = _tokens(clean)
        overlap = authority_tokens & line_tokens
        score = len(overlap)
        ratio = score / max(1, min(len(line_tokens), len(authority_tokens)))
        line_actions = _actions(clean)
        structural_child = raw.startswith(("  -", "    -", "\t-"))
        choose = score >= 3 or (score >= 2 and ratio >= 0.24)
        if authority_actions and line_actions and not (authority_actions & line_actions):
            choose = False
        if structural_child and parent_selected and score >= 1:
            choose = True
        if choose:
            selected.append(clean)
        parent_selected = choose and clean.endswith((':', '：'))
        if len(selected) >= limit:
            break
    return tuple(dict.fromkeys(selected))


_DATE_FORMATS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bDD\s*/\s*MM\s*/\s*YYYY\b", re.I), "%d/%m/%Y"),
    (re.compile(r"\bDD\s*\.\s*MM\s*\.\s*YYYY\b", re.I), "%d.%m.%Y"),
    (re.compile(r"\bYYYY\s*-\s*MM\s*-\s*DD\b", re.I), "%Y-%m-%d"),
    (re.compile(r"\bMM\s*/\s*DD\s*/\s*YYYY\b", re.I), "%m/%d/%Y"),
)


def declared_date_format(text: str) -> str | None:
    for pattern, value in _DATE_FORMATS:
        if pattern.search(str(text)):
            return value
    return None


def mentioned_fields(text: str, fields: Iterable[str]) -> list[str]:
    haystack = str(text).replace("_", " ")
    matches: list[str] = []
    for field in fields:
        phrase = re.escape(str(field).replace("_", " ")).replace(r"\ ", r"\s+")
        if re.search(rf"(?<![A-Za-z0-9_]){phrase}(?![A-Za-z0-9_])", haystack, re.I):
            matches.append(str(field))
    return matches


@dataclass(frozen=True)
class DateRelationPolicy:
    missing_label: str
    before_label: str
    on_or_after_label: str


def date_relation_policy(text: str) -> DateRelationPolicy | None:
    """Extract explicit labels for missing/before/on-or-after date relations."""
    candidates: list[tuple[str, str]] = []
    for match in re.finditer(
        r"(?<![A-Za-z0-9_])([A-Z][A-Za-z0-9 _-]{0,48}?)\s*(?:\(|:)\s*([^);.]+)\)?",
        str(text),
    ):
        label = match.group(1).strip(" -*")
        description = match.group(2).strip()
        if label and description:
            candidates.append((label, description))

    def label_for(pattern: str) -> str:
        values = [label for label, description in candidates if re.search(pattern, description, re.I)]
        return values[0] if len(values) == 1 else ""

    missing = label_for(r"\b(?:no|missing|blank|null|not found)\b")
    before = label_for(r"\b(?:earlier than|before|precedes)\b")
    after = label_for(r"\b(?:on or after|at or after|not before|same or later)\b")
    if not (missing and before and after) or len({missing, before, after}) != 3:
        return None
    return DateRelationPolicy(missing, before, after)


@dataclass(frozen=True)
class MembershipPolicy:
    values: tuple[str, ...]


def membership_policy(text: str) -> MembershipPolicy | None:
    """Extract an explicit `only A and B` membership clause."""
    matches = re.findall(
        r"\b(?:include|keep|retain|contains?)\s+only\s+(.+?)\s+"
        r"(?:customers?|rows?|records?|items?|entries?|statuses?|categories?)\b",
        str(text),
        re.I,
    )
    if len(matches) != 1:
        return None
    raw = re.sub(r"\b(?:the|those|with|whose)\b", " ", matches[0], flags=re.I)
    values = [
        value.strip(" `\"'.,:;()-")
        for value in re.split(r"\s*(?:,|\band\b|\bor\b)\s*", raw, flags=re.I)
    ]
    values = [value for value in values if value and len(value.split()) <= 4]
    return MembershipPolicy(tuple(dict.fromkeys(values))) if len(values) >= 2 else None


@dataclass(frozen=True)
class IntegerBucketPolicy:
    labels: tuple[str, ...]
    cut_points: tuple[float, ...]
    closed: str
    lower_bound: float | None


def integer_bucket_policy(text: str) -> IntegerBucketPolicy | None:
    """Extract ordered numeric range labels declared by public task text."""
    labels = re.findall(r"(?<![A-Za-z0-9])\d+(?:\.\d+)?\s*-\s*\d+(?:\.\d+)?|\d+(?:\.\d+)?\s*\+", str(text))
    labels = [re.sub(r"\s+", "", label) for label in labels]
    labels = list(dict.fromkeys(labels))
    if len(labels) < 2:
        return None
    ranges: list[tuple[float, float | None]] = []
    for label in labels:
        if label.endswith("+"):
            ranges.append((float(label[:-1]), None))
        else:
            lower, upper = label.split("-", 1)
            ranges.append((float(lower), float(upper)))
    if any(ranges[index][0] != ranges[index - 1][1] for index in range(1, len(ranges))):
        return None
    cut_points = tuple(value[0] for value in ranges[1:])
    closed = "left" if re.search(r"\bleft[- ]inclusive\b|\binclude\s+the\s+left\b", str(text), re.I) else "right"
    return IntegerBucketPolicy(tuple(labels), cut_points, closed, ranges[0][0])


def match_required_field(source: str, required_fields: Iterable[str]) -> str | None:
    from flowagent.core.operator_cards.field_contracts import metric_key
    key = metric_key(source)
    matches = [str(field) for field in required_fields if metric_key(str(field)) == key]
    return matches[0] if len(matches) == 1 else None
