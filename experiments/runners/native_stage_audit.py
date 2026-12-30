"""Evidence-based diagnostics for code agents; never use workflow-language metrics."""
from __future__ import annotations

import ast
from collections import Counter
import json
from pathlib import Path
import re


def _json(path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _plan_valid(tasks):
    if not tasks:
        return False
    ids = [str(task.get("task_id", "")) for task in tasks]
    if len(set(ids)) != len(ids) or any(not key for key in ids):
        return False
    graph = {key: set(map(str, task.get("dependent_task_ids", []))) for key, task in zip(ids, tasks)}
    if any(not deps.issubset(set(ids)) for deps in graph.values()):
        return False
    visited = set()
    while len(visited) < len(ids):
        ready = {key for key, deps in graph.items() if key not in visited and deps.issubset(visited)}
        if not ready:
            return False
        visited.update(ready)
    return True


def _calls(code):
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    aliases = {alias.asname or alias.name: alias.name for node in ast.walk(tree)
               if isinstance(node, ast.ImportFrom) for alias in node.names}
    result = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = node.func.id if isinstance(node.func, ast.Name) else node.func.attr if isinstance(node.func, ast.Attribute) else ""
            result.append((aliases.get(name, name), node))
    return result


def observed_semantics(instruction, executed_codes):
    """Limited static checks on code that actually succeeded; not a correctness oracle."""
    calls = [entry for code in executed_codes for entry in _calls(code)]
    names = {name for name, _ in calls}
    text = instruction.lower()
    checks = []
    if "linear regression" in text:
        if "LogisticRegression" in names and "LinearRegression" not in names:
            checks.append({"constraint": "model_family", "expected": "LinearRegression", "observed": "LogisticRegression", "status": "fail"})
        elif "LinearRegression" in names:
            checks.append({"constraint": "model_family", "observed": "LinearRegression call present", "status": "observed_match"})
    if re.search(r"kolmogorov|\bks[- ]test\b", text):
        if "shapiro" in names and not names.intersection({"kstest", "ks_1samp"}):
            checks.append({"constraint": "test_family", "expected": "Kolmogorov-Smirnov", "observed": "Shapiro-Wilk", "status": "fail"})
        elif names.intersection({"kstest", "ks_1samp"}):
            checks.append({"constraint": "test_family", "observed": "KS call present", "status": "observed_match"})
    if "normaliz" in text and "StandardScaler" in names and not re.search(r"z[- ]?score|standard scaler|standardscaler|zero mean", text):
        checks.append({"constraint": "normalization_definition", "observed": "StandardScaler", "status": "ambiguous",
                       "note": "The public normalization wording needs a method definition; do not declare algorithm failure from a final score alone."})
    return {"status": "fail" if any(c["status"] == "fail" for c in checks) else "not_proven",
            "checks": checks, "scope": "Observed executed call names only; no complete data-flow or numerical semantic proof."}


def collect_native_stages(run_dir: Path, method: str, results, public_tasks, score_rows):
    per_task = []
    for result in results:
        task_id = result.task_id
        folder = run_dir / "details" / "native" / task_id
        plan = _json(folder / "plan.json", {})
        nodes = plan.get("tasks", [])
        tools = _json(folder / "tools.json", [])
        detail = _json(run_dir / "details" / (task_id + ".json"), {})
        executed = [str(node.get("code") or "") for node in nodes if node.get("is_finished") and node.get("is_success")]
        if method == "ifa":
            executed = [str(tool.get("code") or "") for tool in tools if tool.get("success")]
        task = public_tasks.get(task_id)
        public_input = _json(folder / "public_input.json", {})
        names = public_input.get("answer_names") or (list(task.output.names) if task else [])
        actual = set(re.findall(r"@([A-Za-z_][A-Za-z0-9_]*)\[", str(result.answer or "")))
        successful = [bool(tool.get("success")) for tool in tools]
        failed_indices = [i for i, success in enumerate(successful) if not success]
        recovered = bool(failed_indices and any(successful[failed_indices[0] + 1:]))
        requests = []
        for path in (run_dir / "details" / "model_calls" / task_id).glob("*.request.json"):
            requests.append(_json(path, {}))
        plan_calls = 0
        node_calls = 0
        for request in requests:
            content = "\n".join(str(message.get("content", "")) for message in request.get("messages", []))
            if "write a plan or modify an existing plan" in content:
                plan_calls += 1
            elif "# Plan Status" in content and "# Tool Info" in content:
                node_calls += 1
        score = score_rows.get(task_id, {})
        if "task_normalized_correct" in score:
            correct = bool(score["task_normalized_correct"])
        else:
            correct = score.get("answer_evaluation") == "pass"
        semantic = observed_semantics(public_input.get("prompt") or (task.instruction if task else ""), executed)
        native = detail.get("native", {})
        per_task.append({"task_id": task_id, "plan_present": bool(nodes) if method == "di" else None,
            "plan_dag_valid": _plan_valid(nodes) if method == "di" else None,
            "planned_nodes": len(nodes), "finished_nodes": sum(bool(n.get("is_finished")) for n in nodes),
            "all_plan_nodes_successful": bool(nodes) and all(n.get("is_finished") and n.get("is_success") for n in nodes) if method == "di" else None,
            "code_generated": any(str(tool.get("code") or "").strip() for tool in tools),
            "tool_attempts": len(tools), "tool_successes": sum(successful), "tool_failures": len(failed_indices),
            "had_execution_failure": bool(failed_indices), "execution_recovered": recovered,
            "recovered_and_answer_correct": recovered and correct,
            "plan_generation_calls": plan_calls if method == "di" else None,
            "node_generation_calls": node_calls if method == "di" else None,
            "plan_regeneration_observed": plan_calls > 1 if method == "di" else None,
            "react_model_calls": len(requests) if method == "ifa" else None,
            "final_answer_event_observed": bool(native.get("final_result")),
            "required_answer_names": names, "missing_answer_names": sorted(set(names) - actual),
            "answer_names_complete": bool(names) and set(names).issubset(actual),
            "answer_equivalent_correct": correct, "semantics": semantic,
            "error": str(result.error or ""),
            "evidence": str(folder.relative_to(run_dir)).replace("\\", "/")})
    counts = {key: sum(row.get(key) is True for row in per_task) for key in (
        "plan_present", "plan_dag_valid", "all_plan_nodes_successful", "code_generated",
        "had_execution_failure", "execution_recovered", "recovered_and_answer_correct",
        "plan_regeneration_observed", "final_answer_event_observed", "answer_names_complete", "answer_equivalent_correct")}
    attempts = {key: sum(row.get(key) or 0 for row in per_task) for key in (
        "planned_nodes", "finished_nodes", "tool_attempts", "tool_successes", "tool_failures",
        "plan_generation_calls", "node_generation_calls", "react_model_calls")}
    return {"method": method, "total": len(per_task), "counts": counts, "attempt_totals": attempts,
            "semantic_conflicts": [r["task_id"] for r in per_task if r["semantics"]["status"] == "fail"],
            "paper": "https://arxiv.org/html/2402.18679v4" if method == "di" else "https://github.com/InfiAgent/InfiAgent",
            "metric_scope": "Local stage diagnostics inspired by the method; not newly claimed original-paper metrics. Presence/success does not prove semantics.",
            "tool_recommender": "not enabled by the current DataInterpreter(tools=[]) configuration" if method == "di" else None,
            "explicit_reflection_prompt": False if method == "di" else None,
            "per_task": per_task}


def render_native_stage_section(data):
    method = data["method"]
    counts = data["counts"]
    totals = data["attempt_totals"]
    n = data["total"]
    lines = ["## 方法阶段与语义检查", ""]
    if method == "di":
        lines.extend(["依据 [Data Interpreter 论文第 3 节](https://arxiv.org/html/2402.18679v4#S3)：层次任务图建模、迭代图细化、可编程节点生成。下面是本地运行证据诊断，不能把结构有效或代码无异常当作语义正确。", "",
            "| 阶段 | 已观察到的结果 | 解释边界 |", "|---|---|---|",
            f"| 层次任务图建模 | {counts['plan_present']}/{n} 有任务计划；{counts['plan_dag_valid']}/{n} 最终任务依赖图结构有效；共 {totals['planned_nodes']} 个最终节点 | 尚无独立的完整语义计划标注 |",
            f"| 可编程节点生成与执行 | {counts['code_generated']}/{n} 有代码；共 {totals['tool_attempts']} 次执行，成功 {totals['tool_successes']} 次、失败 {totals['tool_failures']} 次 | 单元执行成功不代表统计方法或数据处理正确 |",
            f"| 迭代图细化与修正 | {counts['plan_regeneration_observed']} 题有多次计划生成；{counts['had_execution_failure']} 题遇到执行失败；{counts['execution_recovered']} 题后续出现成功执行 | 代码重试不等于任务图改写；未保存的图版本变化不作推断 |",
            f"| 完成与交付 | {counts['all_plan_nodes_successful']}/{n} 最终计划节点全部成功；{counts['answer_names_complete']}/{n} 冻结答案覆盖全部公开名称 | 计划自报完成不等于端到端答案正确 |",
            f"| 最终答案与恢复质量 | 等价正确 {counts['answer_equivalent_correct']}/{n}；发生失败后恢复执行且答案正确 {counts['recovered_and_answer_correct']} 题 | 独立评估最终答案，不以执行状态替代判分 |", "",
            "当前配置为 `tools=[]`、`use_reflection=False`，使用自动执行反馈和代码重试，未启用额外的工具推荐目录及反思提示模块；不声称已复现论文全部配置。论文附录的 CR/NPS/CS 用于其 ML-Benchmark，不直接冒用为本次 InfiAgent 的阶段得分。"])
    else:
        lines.extend(["采用官方 InfiAgent 的 ReAct 交互框架，阶段为模型思考/动作、Python 执行与观察、最终答案；使用统一模型和输入约束，未加载专用 DAAgent 微调权重。", "",
            "| 阶段 | 已观察到的结果 |", "|---|---|",
            f"| ReAct 模型交互 | {totals['react_model_calls']} 次模型调用 |",
            f"| Python 动作 | {counts['code_generated']}/{n} 题有代码；{totals['tool_attempts']} 次执行，成功 {totals['tool_successes']} 次 |",
            f"| 执行反馈与继续尝试 | {counts['had_execution_failure']} 题遇到失败；其中 {counts['execution_recovered']} 题后续执行成功 |",
            f"| 最终事件与答案交付 | {counts['final_answer_event_observed']}/{n} 题保存最终事件；{counts['answer_names_complete']}/{n} 题答案名称完整 |", ""])
    lines.extend(["", "**有限语义核查：** " + ("发现明确方法冲突：" + ", ".join(data["semantic_conflicts"]) if data["semantic_conflicts"] else "未由当前有限规则发现明确方法冲突；其余语义仍待核验。"),
        "完整逐题证据见 `details/native_stage_audit.json`；`observed_match` 只表示成功执行代码中出现目标函数调用，不能据此证明最终计算符合全部要求。", ""])
    return "\n".join(lines)
