import re
from typing import Any, Dict, List

from lark import Lark

from flowagent.utils.answer_generation_semantic_checks import validate_answer_generation_semantics
from flowagent.core.execution.ast_builder import ASTBuilder
from flowagent.core.dsl.grammar import DSL_GRAMMAR


_PARSER = Lark(DSL_GRAMMAR, start="start", parser="lalr", transformer=ASTBuilder())

MONTH_NAMES = {
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
}


def validate_semantic_consistency(user_query: str, dsl: str, plan: List[Dict[str, Any]]) -> Dict[str, Any]:
    errors: list[dict[str, str]] = []
    suggestion_lines: list[str] = []
    query_lower = f" {str(user_query).strip().lower()} "

    try:
        dsl_ast = _PARSER.parse(dsl)
    except Exception as exc:
        return {
            "is_semantically_valid": False,
            "alignment_score": 0.0,
            "errors": [
                {
                    "type": "PARSE_ERROR",
                    "location": "dsl",
                    "description": f"Deterministic semantic check could not parse DSL: {exc}",
                    "why_it_is_wrong": "The semantic checker could not inspect the DSL structure.",
                    "runtime_risk": "Planner cannot benefit from structure-aware semantic feedback.",
                }
            ],
            "missing_or_wrong_steps": [],
            "dsl_correction_suggestion": dsl,
            "final_judgement": "invalid",
        }

    ops = _extract_ops(dsl_ast)
    op_names = [op["name"] for op in ops]

    if any(op_name == "correlation_matrix" for op_name in op_names) and not _is_correlation_query(query_lower):
        errors.append(
            _make_error(
                "OPERATOR_MISUSE",
                "operator correlation_matrix",
                "correlation_matrix is used even though the query does not ask for correlation-style analysis.",
                "For count, difference, ranking, or verification intents, correlation is usually a semantic detour.",
                "The planner may validate the wrong numerical relationship and return unsupported answers.",
            )
        )
        suggestion_lines.append(
            "Replace correlation-style analysis with task-aligned operators such as filtering, counting, sorting, aggregation, "
            "or numeric difference depending on the intent."
        )

    if _looks_like_multibranch_verification(query_lower, ops, plan):
        if _final_step_collapses_to_single_branch(ops, plan):
            errors.append(
                _make_error(
                    "MISSING_STEP",
                    "final verification step",
                    "The query appears to require multiple branch results, but the final verification only consumes one branch.",
                    "Conjunctions like 'and', 'both', month-wise counts, or paired comparisons require joint evidence.",
                    "The DSL may verify only a local sub-claim while missing the full statement semantics.",
                )
            )
            suggestion_lines.append(
                "Rewrite the final reasoning so that all required branches are preserved and jointly verified instead of collapsing to one branch."
            )

    compare_error = _check_comparison_direction(query_lower, ops)
    if compare_error is not None:
        errors.append(compare_error)
        suggestion_lines.append(
            "Ensure that the final verification preserves the original comparison direction from the user query."
        )

    ordering_error = _check_order_semantics(query_lower, op_names)
    if ordering_error is not None:
        errors.append(ordering_error)
        suggestion_lines.append(
            "Queries about latest, earliest, next, or last should include explicit order-aware operators before the final answer step."
        )

    answer_generation_errors = validate_answer_generation_semantics(query_lower, ops)
    if answer_generation_errors:
        errors.extend(answer_generation_errors)
        suggestion_lines.append(
            "Ensure the final answer-generation step preserves all key evidence columns needed by the question, "
            "such as entity + date slots or entity + numeric extremum slots."
        )

    if not errors:
        return {
            "is_semantically_valid": True,
            "alignment_score": 1.0,
            "errors": [],
            "missing_or_wrong_steps": [],
            "dsl_correction_suggestion": dsl,
            "final_judgement": "valid",
        }

    alignment_score = max(0.0, 1.0 - 0.2 * len(errors))
    return {
        "is_semantically_valid": False,
        "alignment_score": alignment_score,
        "errors": errors,
        "missing_or_wrong_steps": [],
        "dsl_correction_suggestion": "\n".join(suggestion_lines) if suggestion_lines else dsl,
        "final_judgement": "invalid",
    }


def _extract_ops(dsl_ast: Dict) -> list[Dict[str, Any]]:
    ops: list[Dict[str, Any]] = []
    bodies = dsl_ast['flows'].values()
    for flow_body in bodies:
        ops.extend(flow_body.get("ops", []))
    return ops


def _is_correlation_query(query_lower: str) -> bool:
    return any(token in query_lower for token in [" correlation ", " correlate ", " relationship ", " associated with "])


def _looks_like_multibranch_verification(query_lower: str, ops: list[Dict[str, Any]], plan: list[Dict[str, Any]]) -> bool:
    if " and " in query_lower or " both " in query_lower or " respectively " in query_lower:
        return True
    mentioned_months = {month for month in MONTH_NAMES if month in query_lower}
    if len(mentioned_months) >= 2:
        return True
    count_steps = sum(1 for op in ops if op.get("name") == "count_rows")
    final_plan_deps = plan[-1].get("dependencies", []) if plan else []
    return count_steps >= 2 or len(final_plan_deps) >= 2


def _final_step_collapses_to_single_branch(ops: list[Dict[str, Any]], plan: list[Dict[str, Any]]) -> bool:
    if not ops or not plan:
        return False
    final_plan_deps = plan[-1].get("dependencies", []) or []
    if len(final_plan_deps) < 2:
        return False

    # 最终步骤可以只消费一张已经合并多分支的表；沿 DSL 引用追溯，不能只数直接参数。
    by_result = {op.get("result_var"): op for op in ops}
    pending = list(_collect_port_refs(ops[-1].get("args", {})))
    visited = set()
    while pending:
        ref = pending.pop()
        match = re.fullmatch(r"(t\d+)(?:\.\w+)?", ref)
        if not match or match.group(1) in visited:
            continue
        name = match.group(1)
        visited.add(name)
        producer = by_result.get(name)
        if producer:
            pending.extend(_collect_port_refs(producer.get("args", {})))
    required = {f"t{dep}" for dep in final_plan_deps if isinstance(dep, int)}
    return bool(required) and not required.issubset(visited)


def _check_comparison_direction(query_lower: str, ops: list[Dict[str, Any]]) -> Dict[str, str] | None:
    if not ops:
        return None
    final_statement = ""
    for op in reversed(ops):
        if op.get("name") == "verify_statement":
            final_statement = str(op.get("args", {}).get("statement", "")).lower()
            break
    if not final_statement:
        return None

    direction_pairs = [
        (" more than ", " less than "),
        (" less than ", " more than "),
        (" greater than ", " less than "),
        (" lower than ", " greater than "),
        (" latest ", " earliest "),
        (" earliest ", " latest "),
    ]
    for expected, opposite in direction_pairs:
        if expected in query_lower and opposite in final_statement:
            return _make_error(
                "SEMANTIC_MISMATCH",
                "final verify_statement",
                f"The final statement uses '{opposite.strip()}' even though the query asks for '{expected.strip()}'.",
                "The comparison direction has flipped between the user intent and the DSL verification target.",
                "The DSL can execute successfully but still verify the opposite claim.",
            )
    return None


def _check_order_semantics(query_lower: str, op_names: list[str]) -> Dict[str, str] | None:
    explicit_order = any(
        token in query_lower
        for token in [" latest ", " earliest ", " next ", " last "]
    )
    positional_order = bool(
        re.search(r"\b(?:immediately|directly)\s+(?:after|before)\b", query_lower)
        or re.search(
            r"\b(?:row|record|episode|game|event|date)\s+(?:after|before)\b",
            query_lower,
        )
    )
    if not explicit_order and not positional_order:
        return None
    if any(name in op_names for name in ["sort_by", "select_ordered_window", "date_or_sequence_next", "top_k"]):
        return None
    return _make_error(
        "MISSING_STEP",
        "ordering logic",
        "The query asks for order-aware semantics, but the DSL has no explicit ordering operator.",
        "Latest, earliest, next, after, before, or last all require an order-aware step.",
        "The final answer may be grounded in an arbitrary row instead of the intended ordered context.",
    )


def _collect_port_refs(value: Any) -> list[str]:
    refs: list[str] = []
    if isinstance(value, str) and re.fullmatch(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)?", value):
        refs.append(value)
    elif isinstance(value, list):
        for item in value:
            refs.extend(_collect_port_refs(item))
    elif isinstance(value, dict):
        for item in value.values():
            refs.extend(_collect_port_refs(item))
    return refs


def _make_error(error_type: str, location: str, description: str, why: str, risk: str) -> Dict[str, str]:
    return {
        "type": error_type,
        "location": location,
        "description": description,
        "why_it_is_wrong": why,
        "runtime_risk": risk,
    }
