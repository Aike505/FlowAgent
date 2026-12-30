"""LATM-inspired verified call examples for structured Operator Cards.

Only validated source bundles contribute. No hidden chain of thought or Gold
values are copied to the runtime Card, and execute() code is unchanged.
"""
from __future__ import annotations
import json
from collections.abc import Mapping

def examples_from_record(record: Mapping, name: str, limit: int = 2) -> list[dict]:
    if (record.get("status") != "validated" or
            (record.get("validation") or {}).get("status") != "passed"):
        return []
    bundle = record.get("bundle") or {}
    operators = {op.get("card", {}).get("name"): op for op in bundle.get("operators", [])}
    names = set(operators)
    if name not in names:
        return []
    examples = []
    outputs = {item.get("step"): list(item.get("columns") or [])
               for item in (record.get("validation") or {}).get("original_execution", {}).get("outputs", [])}
    for step in (bundle.get("plan") or {}).get("steps", []):
        if step.get("operator") != name:
            continue
        params = step.get("parameters")
        input_ref = step.get("input", "input_table")
        if not isinstance(params, dict) or not isinstance(input_ref, str):
            continue
        try:
            params = json.loads(json.dumps(params, allow_nan=False, ensure_ascii=False))
        except (TypeError, ValueError):
            continue
        examples.append({
            "request": str(operators[name].get("source_question") or
                           operators[name].get("card", {}).get("source_question") or
                           operators[name].get("card", {}).get("description") or ""),
            "operator": name, "input_binding": input_ref,
            "parameters": params, "output_binding": str(step.get("id", "")),
            "input_columns": outputs.get(input_ref, []),
            "output_columns": outputs.get(step.get("id"), []),
            "verification": "source_full_table_gold_checked_bundle",
            "provenance": "validated_source_plan_not_independent_atom_oracle",
        })
        if len(examples) >= limit:
            break
    return examples

def wrap_card(card: Mapping, examples: list[dict]) -> dict:
    result = dict(card)
    result["interface_version"] = "latm-style-call-v1"
    result["entrypoint"] = "execute"
    result["invocation_examples"] = examples[:2]
    result["selection_hint"] = str(card.get("description", ""))[:350]
    result["negative_constraints"] = list(card.get("constraints") or [])[:8]
    result["example_provenance"] = ("source_gold_checked_bundle_only" if examples
                                    else "no_verified_source_call_available")
    return result

def prompt_card(card: Mapping, max_examples: int = 1) -> dict:
    """Small planning payload excluding source full QA, solution code and Gold."""
    fields = ("name", "description", "category", "input_ports", "parameters", "returns",
              "statistical_assumptions", "constraints", "selection_hint",
              "negative_constraints", "interface_version")
    result = {field: card[field] for field in fields if field in card}
    result["invocation_examples"] = list(card.get("invocation_examples") or [])[:max(0, min(2, max_examples))]
    return result
