from __future__ import annotations

from decimal import Decimal, InvalidOperation, ROUND_HALF_EVEN, localcontext
import json
import math
from pathlib import Path
import re
from typing import Any, Iterable
import unicodedata

from experiments.runners.schemas import ResultSpec
from experiments.runners.store import load_usage


def _wilson95(successes: int, total: int) -> list[float] | None:
    if total <= 0:
        return None
    z = 1.959963984540054
    probability = successes / total
    denominator = 1.0 + z * z / total
    center = (probability + z * z / (2 * total)) / denominator
    margin = (
        z
        * math.sqrt(
            probability * (1 - probability) / total
            + z * z / (4 * total * total)
        )
        / denominator
    )
    return [max(0.0, center - margin), min(1.0, center + margin)]


def _task_detail_path(result: ResultSpec, run_dir: Path, suffix: str) -> Path:
    safe_id = "".join(
        c if c.isalnum() or c in "-_." else "_" for c in result.task_id
    )
    return run_dir / "details" / f"{safe_id}{suffix}"


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def _load_flowagent_trace(result: ResultSpec, run_dir: Path) -> dict[str, Any]:
    # Older in-memory ResultSpecs may include a trace path. Frozen predictions
    # intentionally omit diagnostics, so support the current details layout too.
    raw_path = result.trace.get("path")
    if isinstance(raw_path, str) and raw_path:
        path = (run_dir / raw_path).resolve()
        if path.is_relative_to(run_dir.resolve()) and path.is_file():
            payload = _read_json(path)
            if "hierarchical_execution" in payload:
                return payload
    runtime = _read_json(_task_detail_path(result, run_dir, ".runtime.json"))
    detail = _read_json(_task_detail_path(result, run_dir, ".json"))
    diagnostics = detail.get("diagnostics", {})
    return {
        "hierarchical_execution": runtime.get("execution_trace", {}),
        "dynamic_completion_attempts": (
            diagnostics.get("dynamic_completion_attempts", [])
            if isinstance(diagnostics, dict) else []
        ),
    }


def _execution_success(result: ResultSpec) -> bool:
    explicit = result.trace.get("execution_success")
    if isinstance(explicit, bool):
        return explicit
    final = result.trace.get("final_execution_success")
    if isinstance(final, bool):
        return final
    if result.trace.get("exit_code") is not None:
        return result.trace.get("exit_code") == 0
    return result.status == "success" and result.method != "flowagent"


def build_protocol_metrics(
    results: Iterable[ResultSpec], run_dir: Path
) -> dict[str, Any]:
    records = list(results)
    task_metrics: list[dict[str, Any]] = []
    # Join CSV usage by task_id; older runs using JSONL remain readable.
    usage_by_task = {str(row["task_id"]): row for row in load_usage(run_dir)
                     if row.get("task_id")}
    dynamic_attempted = 0
    dynamic_succeeded = 0
    recovery_failures = 0
    recovery_eligible = 0
    recovery_recovered = 0
    dsl_applicable = 0
    dsl_generated_count = 0
    dsl_executable_count = 0

    for result in records:
        trace_payload = _load_flowagent_trace(result, run_dir)
        task_usage = result.usage or usage_by_task.get(result.task_id, {})
        detail = _read_json(_task_detail_path(result, run_dir, ".json"))
        detail_result = detail.get("result", {})
        if not isinstance(detail_result, dict):
            detail_result = {}
        explicit_execution = detail_result.get("execution_success")
        execution_success = (
            explicit_execution if isinstance(explicit_execution, bool)
            else _execution_success(result)
        )
        is_flowagent = result.method in {"flowagent", "table_craft_dsl"}
        dsl_generated = None
        dsl_executable = None
        if is_flowagent:
            dsl_applicable += 1
            dsl_path = _task_detail_path(result, run_dir, ".flowdsl")
            dsl_generated = bool(detail_result.get("dsl_generated")) or (
                dsl_path.is_file() and bool(dsl_path.read_text(encoding="utf-8").strip())
            )
            dsl_executable = bool(dsl_generated and execution_success)
            dsl_generated_count += int(dsl_generated)
            dsl_executable_count += int(dsl_executable)
        cts = result.status == "success"
        attempts = trace_payload.get("dynamic_completion_attempts", [])
        if not isinstance(attempts, list):
            attempts = []
        d_attempted = len(attempts)
        d_succeeded = sum(item.get("status") == "succeeded" for item in attempts)
        dynamic_attempted += d_attempted
        dynamic_succeeded += d_succeeded

        hierarchical = trace_payload.get("hierarchical_execution", {})
        recovery = hierarchical.get("recovery_trace", {}) if isinstance(hierarchical, dict) else {}
        events = recovery.get("events", []) if isinstance(recovery, dict) else []
        replayed = set(recovery.get("replayed_nodes", [])) if isinstance(recovery, dict) else set()
        node_status = {
            str(item.get("node_id")): str(item.get("status"))
            for item in hierarchical.get("node_trace", [])
        } if isinstance(hierarchical, dict) else {}
        eligible_events = [
            item for item in events if item.get("decision", {}).get("allowed") is True
        ]
        recovered_events = [
            item
            for item in eligible_events
            if item.get("node_id") in replayed
            and node_status.get(str(item.get("node_id"))) == "committed"
        ]
        recovery_failures += len(events)
        recovery_eligible += len(eligible_events)
        recovery_recovered += len(recovered_events)
        task_metrics.append(
            {
                "task_id": result.task_id,
                "dsl_generated": dsl_generated,
                "dsl_executable": dsl_executable,
                "execution_success": execution_success,
                "complete_task_success": cts,
                "dynamic_completion": {
                    "attempted": d_attempted,
                    "succeeded": d_succeeded,
                },
                "recovery": {
                    "N_f": len(events),
                    "N_e": len(eligible_events),
                    "N_r": len(recovered_events),
                },
                "latency": {
                    "execution_stage_seconds": task_usage.get(
                        "execution_stage_seconds", task_usage.get("execution_seconds")
                    ),
                    "materialization_seconds": task_usage.get(
                        "materialization_seconds", 0.0
                    ),
                    "overall_wall_seconds": task_usage.get("wall_seconds"),
                },
            }
        )

    count = len(records)
    execution_count = sum(item["execution_success"] for item in task_metrics)
    cts_count = sum(item["complete_task_success"] for item in task_metrics)
    return {
        "schema_version": "1.2",
        "task_count": count,
        "dsl": {
            "applicable_tasks": dsl_applicable,
            "generated": {
                "count": dsl_generated_count,
                "rate": dsl_generated_count / dsl_applicable if dsl_applicable else None,
            },
            "executable": {
                "count": dsl_executable_count,
                "rate": dsl_executable_count / dsl_applicable if dsl_applicable else None,
            },
            "executable_given_generated": {
                "count": dsl_executable_count,
                "denominator": dsl_generated_count,
                "rate": dsl_executable_count / dsl_generated_count if dsl_generated_count else None,
            },
        },
        "execution_success": {
            "count": execution_count,
            "rate": execution_count / count if count else 0.0,
            "wilson_95_ci": _wilson95(execution_count, count),
        },
        "complete_task_success": {
            "count": cts_count,
            "rate": cts_count / count if count else 0.0,
            "wilson_95_ci": _wilson95(cts_count, count),
        },
        "dynamic_completion_success": {
            "N_attempted": dynamic_attempted,
            "N_succeeded": dynamic_succeeded,
            "rate": dynamic_succeeded / dynamic_attempted if dynamic_attempted else None,
        },
        "recovery": {
            "N_f": recovery_failures,
            "N_e": recovery_eligible,
            "N_r": recovery_recovered,
            "rate": recovery_recovered / recovery_eligible if recovery_eligible else None,
        },
        "task_metrics": task_metrics,
    }


# Additional InfiAgent diagnostics. The upstream evaluator supplies the official scores.
ANSWER_EQUIVALENCE_POLICY = "infiagent_answer_equivalence_v1"
_EQUIVALENCE_NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")
_CONTINUOUS = re.compile(r"(?:^|_)(?:mean|average|median|std|sd|stdev|variance|mse|rmse|correlation|coefficient|accuracy|percentage|percent|ratio|rate|skewness|kurtosis)(?:_|$)", re.I)
_DISCRETE = re.compile(r"(?:^|_)(?:count|counts|total|year|years|id|ids|rank|index)(?:_|$)", re.I)


def decimal_number(value):
    text = str(value).strip()
    if len(text) > 256 or not _EQUIVALENCE_NUMBER.fullmatch(text):
        return None
    try:
        number = Decimal(text)
        return number if number.is_finite() and abs(number.adjusted()) <= 300 else None
    except InvalidOperation:
        return None


def compare_answer(response, label, name, tolerance=1e-6):
    """Return auditable equivalence, never an LLM judgement or a task-ID rule.

    Decimal labels represent their stated precision. Integer labels representing
    continuous metrics may also be rounded. Counts/years/IDs stay exact; p-values
    keep the base tolerance. Coarsely printed predictions are not used to relax
    the label precision. This tests answer agreement, not method correctness.
    """
    if response is None:
        return {"correct": False, "reason": "missing_tag"}
    if re.search(r"(?:^|_)(?:id|ids|identifier|code)(?:_|$)", name, re.I):
        return {"correct": str(response).strip() == str(label).strip(), "reason": "exact_identifier"}
    actual, expected = decimal_number(response), decimal_number(label)
    if actual is not None and expected is not None:
        difference = abs(actual - expected)
        detail = {"actual": str(actual), "expected": str(expected), "absolute_difference": str(difference)}
        if _DISCRETE.search(name) and not _CONTINUOUS.search(name):
            return {**detail, "correct": actual == expected, "reason": "exact_discrete_value"}
        if difference < Decimal(str(tolerance)):
            return {**detail, "correct": True, "reason": "base_numeric_tolerance"}
        is_p_value = bool(re.search(r"(?:^|_)p_?value(?:_|$)", name, re.I))
        # An unspecified integer is not automatically a rounded measurement.
        rounded_measurement = ("." in str(label) or "e" in str(label).lower() or bool(_CONTINUOUS.search(name)))
        if rounded_measurement and not is_p_value:
            quantum = Decimal(1).scaleb(expected.as_tuple().exponent)
            with localcontext() as context:
                context.prec = 700
                rounded = actual.quantize(quantum, rounding=ROUND_HALF_EVEN)
            return {**detail, "correct": rounded == expected, "reason": "reference_numeric_precision",
                    "reference_quantum": str(quantum), "rounded_prediction": str(rounded)}
        return {**detail, "correct": False, "reason": "numeric_value_mismatch"}
    # Reject NaN/Inf tokens even if the strings happen to agree.
    if str(response).strip().casefold() in {"nan", "inf", "+inf", "-inf", "infinity"}:
        return {"correct": False, "reason": "non_finite_value"}
    def text(value):
        return " ".join(unicodedata.normalize("NFKC", str(value)).strip().split())
    left, right = text(response), text(label)
    if left == right:
        return {"correct": True, "reason": "exact_text"}
    decision = bool(re.search(r"normal|distribution|decision|significan|relationship|verdict|status|label", name, re.I))
    if decision and left.casefold() == right.casefold():
        return {"correct": True, "reason": "decision_text_case"}
    if re.search(r"normal|distribution", name, re.I):
        aliases = {**{word: "normal" for word in ("yes", "true", "normal", "normally distributed", "normal distribution")},
                   **{word: "not_normal" for word in ("no", "false", "not normal", "not normally distributed", "non-normal", "nonnormal")}}
        a, b = aliases.get(left.casefold()), aliases.get(right.casefold())
        if a is not None and a == b:
            return {"correct": True, "reason": "normality_decision_alias", "canonical": a}
    return {"correct": False, "reason": "text_value_mismatch"}


_PRECISION = re.compile(r"(?:to|with|keep|保留)\s+(\d+|one|two|three|four|一|二|两|三|四)\s*(?:decimal\s*(?:places?|points?)|位小数)", re.I)
_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4}
_TAG = re.compile(r"@(\w+)\[([^\]\r\n]*)\]")
_FORMAT_NUMBER = re.compile(r"[+-]?\d+(?:\.(\d+))?")


def audit_answer_format(answer: str, answer_format: str, output_names: tuple[str, ...]) -> dict:
    """只审查可明确归属的单标签数值精度；混合输出或不明确要求不猜测。"""
    matches = _PRECISION.findall(answer_format or "")
    if len(output_names) != 1 or not matches or len(set(x.lower() for x in matches)) != 1:
        return {"status": "not_checked", "reason": "ambiguous_or_no_precision_requirement"}
    raw_digits = matches[0].lower()
    digits = int(raw_digits) if raw_digits.isdigit() else _WORDS[raw_digits]
    values = [value.strip() for name, value in _TAG.findall(answer or "") if name == output_names[0]]
    if len(values) != 1:
        return {"status": "fail", "reason": "missing_or_duplicate_tag", "required_decimals": digits}
    number = _FORMAT_NUMBER.fullmatch(values[0])
    if not number:
        return {"status": "fail", "reason": "not_decimal_number", "required_decimals": digits}
    actual = len(number.group(1) or "")
    return {"status": "pass" if actual == digits else "fail", "reason": "decimal_places",
            "required_decimals": digits, "actual_decimals": actual}


def audit_public_constraints(instruction, detail):
    checks = []
    plan = (detail.get("planning") or {}).get("operator_plan") or []
    # 多流程轨迹以子任务为键，单流程轨迹直接保存步骤列表。
    if isinstance(plan, dict):
        plan = [step for steps in plan.values() if isinstance(steps, list)
                for step in steps if isinstance(step, dict)]
    elif isinstance(plan, list):
        plan = [step for step in plan if isinstance(step, dict)]
    else:
        plan = []
    result = detail.get("result") or {}
    rows = []
    def visit(value):
        if isinstance(value, dict):
            if value.get("type") == "table":
                rows.extend(item for item in value.get("rows", []) if isinstance(item, dict))
            else:
                for child in value.values():
                    visit(child)
    visit(result.get("execution_result", {}))
    text = instruction.lower()
    expected = "ks" if re.search(r"kolmogorov|\bks[- ]test\b", text) else (
        "shapiro" if "shapiro" in text else "pearson" if "pearson" in text else "spearman" if "spearman" in text else None)
    def canonical(value):
        key = str(value).lower().replace("-", "_")
        return {"normality": "shapiro", "shapiro_wilk": "shapiro", "kstest": "ks",
                "kolmogorov_smirnov": "ks", "ks_1samp": "ks"}.get(key, key)
    if expected:
        methods = {canonical(row["test"]) for row in rows if "test" in row}
        if not methods:
            methods = {canonical((step.get("parameters") or {}).get("test", "normality"))
                       for step in plan if step.get("operator") == "hypothesis_test"}
        if methods:
            checks.append({"constraint": "statistical_method", "expected": expected,
                           "observed": sorted(methods), "status": "pass" if expected in methods else "fail"})
    regressions = [step for step in plan if step.get("operator") == "simple_regression"]
    ratio = re.search(r"(?:split[^.\n]{0,100}?(\d+)\s*[-/]\s*(\d+))", text)
    test_size = None
    if ratio and int(ratio[1]) + int(ratio[2]) == 100:
        test_size = int(ratio[2]) / 100
    percent = re.search(r"test(?:ing)?\s+set\s*\((\d+(?:\.\d+)?)%\)", text)
    if test_size is None and percent:
        test_size = float(percent[1]) / 100
    if regressions and test_size is not None:
        counts = [(int(row["train_rows"]), int(row["test_rows"])) for row in rows
                  if "train_rows" in row and "test_rows" in row]
        if counts:
            for train, test in counts:
                expected_count = math.ceil((train + test) * test_size)
                checks.append({"constraint": "test_split_count", "expected_test_size": test_size,
                    "expected_test_rows": expected_count, "observed_test_rows": test,
                    "total_usable_rows": train + test, "status": "pass" if test == expected_count else "fail"})
    return {"status": "fail" if any(check["status"] == "fail" for check in checks) else "pass" if checks else "not_checked",
            "checks": checks, "scope": "limited observed public constraints; not a proof of complete semantic correctness"}
