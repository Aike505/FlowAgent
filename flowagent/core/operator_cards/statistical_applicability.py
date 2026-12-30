"""Conservative, evidence-scoped checks for analytical operator preconditions.

This module does not infer a statistical method or execute significance tests.
Callers must supply observed evidence and explicitly declared requirements.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal, Mapping

Status = Literal["supported", "violated", "unknown"]


@dataclass(frozen=True)
class ApplicabilityCheck:
    requirement: str
    status: Status
    evidence: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def check_applicability(
    requirements: Mapping[str, Any], evidence: Mapping[str, Any]
) -> dict[str, Any]:
    """Check numeric fields and minimum paired observations without guessing.

    `requirements`: numeric_fields: list[str], optional min_pairs: int,
    pair: list[str]. `evidence`: columns: {name: {numeric_dtype: bool|None}},
    optional paired_count: {fields: list[str], count: int, scope: 'complete_table'
    or a sample scope}. A sample can demonstrate that enough pairs exist, but
    cannot establish that the complete table has too few pairs.
    """
    unknown_keys = set(requirements) - {"numeric_fields", "min_pairs", "pair"}
    if unknown_keys:
        raise ValueError(f"Unsupported requirements: {sorted(unknown_keys)}")
    numeric_fields = requirements.get("numeric_fields", [])
    if not isinstance(numeric_fields, (list, tuple)) or not all(
        isinstance(name, str) and name for name in numeric_fields
    ):
        raise ValueError("numeric_fields must contain field names")
    if "pair" in requirements and "min_pairs" not in requirements:
        raise ValueError("pair requires min_pairs")
    checks: list[ApplicabilityCheck] = []
    columns = evidence.get("columns") or {}
    for name in numeric_fields:
        value = (columns.get(name) or {}).get("numeric_dtype")
        status: Status = "supported" if value is True else "violated" if value is False else "unknown"
        checks.append(ApplicabilityCheck(f"numeric:{name}", status, "declared dtype evidence"))

    if "min_pairs" in requirements:
        threshold = requirements["min_pairs"]
        pair = requirements.get("pair")
        if not isinstance(threshold, int) or isinstance(threshold, bool) or threshold < 0:
            raise ValueError("min_pairs must be a nonnegative integer")
        if not isinstance(pair, (list, tuple)) or len(pair) != 2 or not all(isinstance(x, str) for x in pair):
            raise ValueError("pair must contain two field names")
        observed = evidence.get("paired_count") or {}
        count = observed.get("count")
        same_fields = observed.get("fields") == list(pair)
        valid_count = isinstance(count, int) and not isinstance(count, bool) and count >= 0
        if not same_fields or not valid_count:
            status = "unknown"
        elif count >= threshold:
            status = "supported"
        elif observed.get("scope") == "complete_table":
            status = "violated"
        else:
            status = "unknown"
        checks.append(ApplicabilityCheck("minimum_paired_observations", status, "paired count and scope"))

    # Missing requirements do not establish applicability.
    overall: Status = ("violated" if any(c.status == "violated" for c in checks)
                       else "unknown" if not checks or any(c.status == "unknown" for c in checks)
                       else "supported")
    return {"status": overall, "checks": [c.to_dict() for c in checks]}
