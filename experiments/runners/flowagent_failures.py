"""Trace frozen planning failures to observed gates; never infer missing capability from no DSL."""
from __future__ import annotations

import ast
from collections import Counter
import json
from pathlib import Path
import re


def diagnose_generation_failure(run_dir: Path, task_id: str, detail: dict):
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", task_id)
    path = run_dir / "details" / "logs" / (safe + ".log")
    if not path.exists():
        path = run_dir / "details" / (safe + ".log")
    text = path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""
    lines = [re.sub(r"\x1b\[[0-9;]*m", "", line) for line in text.splitlines()]
    failure = (detail.get("planning") or {}).get("failure") or {}
    final = str(failure.get("validation") or "")
    events = []
    semantic = []
    selection = []
    for number, line in enumerate(lines, 1):
        if "semantic_validator" in line and "errors :" in line:
            try:
                value = ast.literal_eval(line.split("errors :", 1)[1].strip())
                if isinstance(value, list) and value:
                    semantic = value
                    events.append({"line": number, "stage": "semantic_validation", "message": str(value)})
            except (ValueError, SyntaxError):
                pass
        if "Operator selection is incomplete" in line:
            if "failures=" in line:
                try:
                    selection = ast.literal_eval(line.split("failures=", 1)[1].rstrip("."))
                except (ValueError, SyntaxError):
                    pass
            events.append({"line": number, "stage": "operator_grounding", "message": line.split(" - ", 1)[-1]})
        elif "flowagent.core.execution.validator:" in line and "Validation Failed | Error:" in line:
            message = line.split("Validation Failed | Error:", 1)[1].strip()
            events.append({"line": number, "stage": "preflight" if "Preflight failed" in message else "static_parameters", "message": message})
        elif "Global Planner] Attempt" in line and "failed:" in line:
            events.append({"line": number, "stage": "global_plan", "message": line.split("failed:", 1)[1].strip()})
        elif "Local Flow construction failed" in line:
            events.append({"line": number, "stage": "flow_output_binding", "message": line.split(" - ", 1)[-1]})
    source_file = path.relative_to(run_dir).as_posix()
    if not events:
        for checkpoint in (detail.get("planning") or {}).get("failure_events", []):
            payload = checkpoint.get("payload") or {}
            stage = payload.get("failure_stage")
            if stage:
                events.append({"line": None, "stage": stage,
                    "message": str(payload.get("error") or payload.get("errors") or "")})
        if events:
            source_file = f"details/{safe}.json"
    if not events and final.startswith("dsl_parse failed"):
        events.append({"line": None, "stage": "dsl_parse", "message": final})
        source_file = f"details/{safe}.json"
    # Prefer the terminal gate; earlier preflight errors are retained in events.
    wanted = ("operator_grounding" if "operator selection incomplete" in final else
              "semantic_validation" if "Semantic validation failed" in final else
              "preflight" if "Deterministic validation failed" in final else None)
    candidates = [event for event in events if not wanted or event["stage"] == wanted]
    observed = candidates[-1] if candidates else (events[-1] if events else {})
    message = observed.get("message") or final or str((detail.get("result") or {}).get("error") or "Evidence unavailable")
    stage = observed.get("stage", "unobserved")
    code = {"global_plan": "invalid_global_reference", "flow_output_binding": "named_output_binding_failure",
            "operator_grounding": "artifact_or_grounding_failure", "semantic_validation": "semantic_contract_rejection",
            "static_parameters": "static_parameter_rejection", "preflight": "preflight_rejection",
            "dsl_parse": "dsl_parse_rejection"}.get(stage, "unobserved_failure")
    if stage == "static_parameters" and "unknown parameter: 'round_to'" in message:
        code = "deprecated_round_to_injection"
    elif stage == "semantic_validation" and "generate_text_answer" in message:
        code = "analysis_misrouted_to_text"
    elif stage == "semantic_validation" and ("missing_aggregation" in message or "missing 'median'" in message or "does not compute the median" in message):
        code = "incomplete_grouped_aggregations"
    elif stage == "semantic_validation" and "r_value" in message and "correlation_coefficient" in message:
        code = "metric_field_alias_contract_conflict"
    elif stage == "preflight" and "not numeric" in message:
        code = "operator_input_type_mismatch"
    elif stage == "preflight" and "length at least 2" in message:
        code = "insufficient_samples_for_selected_test"
    return {"task_id": task_id, "code": code, "stage": stage, "raw_error": message,
            "evidence_file": source_file, "evidence_line": observed.get("line"),
            "earliest_observed_error": events[0] if events else None,
            "events": events, "semantic_errors": semantic, "selection_failures": selection,
            "candidate_dsl_observed": "[DSL Candidate]" in text or "Broken DSL:" in str(failure.get("feedback", "")),
            "scope": "Observed rejection evidence; no Gold, model call or operator execution. A gate rejection alone does not prove capability is absent."}


def collect_generation_failures(run_dir: Path, results):
    records = []
    for result in results:
        if result.method != "flowagent":
            continue
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", result.task_id)
        dsl = run_dir / "details" / (safe + ".flowdsl")
        if dsl.exists() and dsl.read_text(encoding="utf-8").strip():
            continue
        path = run_dir / "details" / (safe + ".json")
        detail = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        records.append(diagnose_generation_failure(run_dir, result.task_id, detail))
    return {"policy": "flowagent_generation_failure_v1", "counts": dict(Counter(row["code"] for row in records)),
            "stage_counts": dict(Counter(row["stage"] for row in records)), "per_task": records}


def render_generation_failures(data):
    lines = ["## 未产出最终 DSL 的原始原因", "",
             "未产出验收后的最终 DSL，不等于模型没有生成候选代码，也不等于算子库缺少能力。下表来自原始日志，保留最早异常和最终阻断链；完整证据见审计目录中的 `generation_failure_audit.json`。", "",
             "| Task | 阻断阶段 | 细分原因 | 原始证据 |", "|---|---|---|---|"]
    for row in data["per_task"]:
        message = row["raw_error"].replace("|", "/").replace("\n", " ")
        # Structured semantic messages are expanded in the JSON; keep tables legible.
        if row["semantic_errors"] and row["stage"] == "semantic_validation":
            message = "; ".join(str(error.get("description", error)) for error in row["semantic_errors"])
        message = re.sub(r"\s+", " ", message).replace("|", "/")
        link = f"[{row['evidence_file']}:{row['evidence_line'] or 'JSON'}]({row['evidence_file']})"
        lines.append(f"| {row['task_id']} | {row['stage']} | {row['code']}: {message[:480]} | {link} |")
    return "\n".join(lines)
