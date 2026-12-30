"""Deterministic process evaluation of frozen FlowAgent runs, without execution."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from lark import Lark
from flowagent.core.dsl.grammar import DSL_GRAMMAR


def _read(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def audit_flowagent_process(results, run_dir: Path, public_tasks, scores):
    parser = Lark(DSL_GRAMMAR, start="start", parser="lalr")
    rows = []
    for result in results:
        if result.method != "flowagent":
            continue
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in result.task_id)
        detail = _read(run_dir / "details" / (safe + ".json"))
        planning = detail.get("planning") or {}
        actual = detail.get("result") or {}
        path = run_dir / "details" / (safe + ".flowdsl")
        dsl = path.read_text(encoding="utf-8") if path.exists() else ""
        generated = bool(dsl.strip())
        syntax_valid = None
        syntax_error = None
        if generated:
            try:
                parser.parse(dsl)
                syntax_valid = True
            except Exception as exc:
                syntax_valid = False
                syntax_error = type(exc).__name__
        answer = str(result.answer or "")
        matches = re.findall(r"@([A-Za-z_][A-Za-z0-9_]*)\[([^\r\n]*?)\]", answer)
        found = {name for name, _ in matches}
        task = public_tasks.get(result.task_id)
        expected = list(task.output.names) if task else []
        resolutions = actual.get("answer_binding_resolution") or []
        bindings = actual.get("answer_bindings") or {}
        value_conflicts = [name for name in found if len({v for key, v in matches if key == name}) > 1]
        execution = actual.get("execution_success")
        if not isinstance(execution, bool):
            execution = result.trace.get("execution_success")
        score = scores.get(result.task_id, {})
        static = planning.get("dsl_static_validation") or {}
        static_observed = bool(generated and static.get("dsl_sha256") == hashlib.sha256(dsl.rstrip("\r\n").encode("utf-8")).hexdigest())
        row = {"task_id": result.task_id, "dsl_generated": generated,
               "dsl_syntax_valid": syntax_valid, "dsl_syntax_error": syntax_error,
               "dsl_static_valid": static.get("parameters_and_references") if static_observed else None,
               "planning_validation_recorded": planning.get("validation") == "Passed" if planning.get("validation") else None,
               "execution_success": execution if isinstance(execution, bool) else None,
               "raw_answer_available": bool(bindings),
               "binding_resolution_success": all(item.get("status") == "resolved" for item in resolutions) if resolutions else None,
               "answer_nonempty": bool(answer.strip()), "answer_tags_present": bool(matches),
               "answer_names_complete": set(expected).issubset(found) if expected else None,
               "status_success": result.status == "success",
               "raw_answer_correct": None,  # requires an independent raw-value reference
               "missing_answer_names": sorted(set(expected) - found), "conflicting_answer_names": value_conflicts,
               "strict_correct": score.get("task_strict_correct"),
               "equivalent_correct": score.get("task_normalized_correct"),
               "error": result.error or actual.get("error")}
        row["first_observed_failure"] = next((name for name in (
            "dsl_generated", "dsl_syntax_valid", "execution_success", "answer_nonempty", "answer_names_complete", "equivalent_correct")
            if row.get(name) is False), None)
        rows.append(row)
    n = len(rows)
    metrics = {}
    for key in ("dsl_generated", "dsl_syntax_valid", "dsl_static_valid", "planning_validation_recorded", "execution_success",
                "raw_answer_available", "binding_resolution_success", "answer_nonempty", "answer_tags_present",
                "answer_names_complete", "raw_answer_correct", "status_success", "strict_correct", "equivalent_correct"):
        values = [row[key] for row in rows]
        passed, failed = sum(x is True for x in values), sum(x is False for x in values)
        metrics[key] = {"pass": passed, "fail": failed, "not_observed": n - passed - failed,
                        "total": n, "rate_all": passed / n if n and passed + failed else None,
                        "rate_observed": passed / (passed + failed) if passed + failed else None}
    generated = metrics["dsl_generated"]["pass"]
    metrics["execution_given_generated"] = {
        "pass": sum(row["dsl_generated"] and row["execution_success"] is True for row in rows),
        "denominator": generated,
        "rate": sum(row["dsl_generated"] and row["execution_success"] is True for row in rows) / generated if generated else None}
    for key in ("dsl_syntax_valid", "dsl_static_valid"):
        passed = sum(row["dsl_generated"] and row[key] is True for row in rows)
        metrics[key + "_given_generated"] = {"pass": passed, "denominator": generated,
            "not_observed": sum(row["dsl_generated"] and row[key] is None for row in rows),
            "rate": passed / generated if generated and any(row["dsl_generated"] and row[key] is not None for row in rows) else None}
    return {"policy": "flowagent_process_v1", "metrics": metrics,
            "grammar_sha256": hashlib.sha256(DSL_GRAMMAR.encode("utf-8")).hexdigest(),
            "public_contract_scope": "current public TaskSpecs for answer names; historical generation input can differ",
            "failure_stages": dict(Counter(row["first_observed_failure"] or "no_observed_failure" for row in rows)),
            "scope": "Syntax replay only; stored planning validation is not an independent parameter or semantic proof. No model or operator execution.",
            "per_task": rows}


def render_process_section(data):
    labels = {"dsl_generated":"DSL 产出", "dsl_syntax_valid":"DSL 语法有效（仅解析）", "dsl_static_valid":"DSL 静态参数和引用有效（同哈希证据）",
              "planning_validation_recorded":"保存了规划验收通过证据", "execution_success":"最终计算执行成功",
              "raw_answer_available":"原始绑定答案可用", "binding_resolution_success":"已记录绑定解析成功",
              "answer_nonempty":"非空答案", "answer_names_complete":"公开答案名称完整",
              "raw_answer_correct":"原始值独立正确性（需独立参照）", "status_success":"运行完成状态 success",
              "strict_correct":"原始严格答案正确", "equivalent_correct":"答案等价正确"}
    lines = ["## FlowAgent 过程评估", "", "| 阶段 | 通过 | 失败 | 未观察 | 全体通过率 |", "|---|---:|---:|---:|---:|"]
    for key, label in labels.items():
        metric = data["metrics"][key]
        rate = f"{metric['rate_all']:.2%}" if metric["rate_all"] is not None else "N/A"
        lines.append(f"| {label} | {metric['pass']} | {metric['fail']} | {metric['not_observed']} | {rate} |")
    ratio = data["metrics"]["execution_given_generated"]
    lines.extend(["", f"执行成功/DSL产出：{ratio['pass']}/{ratio['denominator']}。总体分母与条件分母同时保留。",
                  "未观察不视为失败或成功。语法有效、规划验收与实际执行均不能单独证明方法、参数或结果语义正确。逐题证据见审计目录中的 `dsl_process_audit.json`。", ""])
    return "\n".join(lines)
