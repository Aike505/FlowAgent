from __future__ import annotations

import argparse
import html
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.runners.store import RunStore
from flowagent.library.operator_library.statistical_analysis.operators.detect_outliers_zscore import (
    execute as detect_outliers_zscore,
)
from flowagent.library.operator_library.table_query.operators.exclude_rows_by_keys import (
    execute as exclude_rows_by_keys,
)


EXPECTED_TASKS = {
    "infiagent-144",
    "infiagent-309",
    "infiagent-415",
    "infiagent-495",
}


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_new(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)


def _non_empty_exclusion_mechanism() -> dict[str, Any]:
    source = pd.DataFrame(
        {
            "Year": [2000, 2001, 2002, 2003, 2004],
            "Architecture": [10.0, 10.0, 10.0, 10.0, 100.0],
        }
    )
    exclusions = detect_outliers_zscore(
        source, col="Architecture", threshold=1.5
    )["out_1"]
    remaining = exclude_rows_by_keys(source, exclusions, keys="Year")["out_1"]
    removed = sorted(set(source["Year"]) - set(remaining["Year"]))
    passed = (
        not exclusions.empty
        and removed == exclusions["Year"].astype(int).tolist()
        and len(remaining) == len(source) - len(exclusions)
    )
    return {
        "name": "non_empty_exclusions_mechanism_test",
        "status": "pass" if passed else "fail",
        "input_rows": int(len(source)),
        "exclusion_rows": int(len(exclusions)),
        "excluded_keys": exclusions["Year"].astype(int).tolist(),
        "removed_keys": [int(value) for value in removed],
        "remaining_rows": int(len(remaining)),
        "threshold": 1.5,
        "key": "Year",
    }


def _before_after_html(summary: dict[str, Any]) -> str:
    rows = []
    for item in summary["tasks"]:
        rows.append(
            "<tr>"
            f"<td>{html.escape(item['task_id'])}</td>"
            f"<td>{html.escape(item['previous_run_id'])}</td>"
            f"<td>{html.escape(item['current_run_id'])}</td>"
            f"<td>{html.escape(item['execution_status'])}</td>"
            f"<td>{html.escape(str(item['strict_gate']))}</td>"
            f"<td>{html.escape(str(item['official_correct']))}</td>"
            f"<td>{html.escape(str(item['strict_correct']))}</td>"
            "</tr>"
        )
    return """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>FlowAgent 4.2 Strict 复测</title>
<style>body{font-family:Arial,"Microsoft YaHei",sans-serif;margin:32px;color:#172033}
h1{font-size:24px}table{border-collapse:collapse;width:100%;margin-top:18px}
th,td{border:1px solid #cbd5e1;padding:8px;text-align:left;vertical-align:top}
th{background:#eaf2ff}.pass{color:#087443;font-weight:700}.fail{color:#b42318;font-weight:700}
code{background:#f1f5f9;padding:2px 5px}</style></head><body>
<h1>FlowAgent 4.2 严格性回归与四案例真实复测</h1>
<p>本页只展示同一全新 Run、同一冻结配置的四题结果，不拼接历史成功 Trace。</p>
<p>Run：<code>""" + html.escape(summary["run_id"]) + """</code>；总体：<span class=""" + (
        "pass" if summary["overall_status"] == "pass" else "fail"
    ) + "\">" + html.escape(summary["overall_status"]) + """</span></p>
<table><thead><tr><th>任务</th><th>上一版来源 Run</th><th>本次统一 Run</th><th>执行</th><th>G1-G8</th><th>Official</th><th>Strict</th></tr></thead><tbody>""" + "".join(rows) + """</tbody></table>
</body></html>"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit one frozen strict four-task run")
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument(
        "--baseline-summary",
        type=Path,
        default=Path("experiments/planning_pilot/flowagent_4_2_4_3_runs.json"),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    store = RunStore(args.run_dir)
    manifest = store.verify_completed()
    config = manifest["config"]
    selected = set(manifest["task_ids"])
    if selected != EXPECTED_TASKS:
        raise RuntimeError(
            f"Strict four-task audit requires exactly {sorted(EXPECTED_TASKS)}, got {sorted(selected)}"
        )
    if config.get("method") != "flowagent" or not config.get("method_config", {}).get(
        "strict_mode", False
    ):
        raise RuntimeError("Run is not a FlowAgent strict_mode run")

    task_metrics_payload = _load(args.run_dir / "task_metrics.json")
    batch_metrics_payload = _load(args.run_dir / "batch_metrics.json")
    task_metrics = {
        item["task_id"]: item
        for item in task_metrics_payload.get("task_metrics", [])
    }
    batch_metrics = batch_metrics_payload.get("batch_metrics", {})
    g8_batch_valid = (
        batch_metrics.get("counts", {}).get("requested") == 4
        and len(task_metrics) == 4
        and set(task_metrics) == EXPECTED_TASKS
    )

    baseline = _load(args.baseline_summary)
    previous_runs = {
        item["task_id"]: item.get("run_id", "") for item in baseline.get("runs", [])
    }
    predictions = {item.task_id: item for item in store.load_results()}
    task_reports: list[dict[str, Any]] = []
    all_state_diffs: list[dict[str, Any]] = []
    all_resolutions: list[dict[str, Any]] = []
    all_overrides: list[dict[str, Any]] = []
    comparison_tasks: list[dict[str, Any]] = []

    for task_id in sorted(EXPECTED_TASKS):
        result = predictions[task_id]
        trace_path = args.run_dir / str(result.trace.get("path") or "")
        trace = _load(trace_path)
        report = dict(trace.get("strict_consistency", {}))
        gates = dict(report.get("gates", {}))
        metric = task_metrics.get(task_id, {})
        task_g8 = g8_batch_valid and metric.get("task_id") == task_id
        gates["G8"] = {
            "name": "evaluator_ownership",
            "status": "pass" if task_g8 else "fail",
            "task_metrics_record": metric,
            "batch_metrics_run_id": batch_metrics_payload.get("run_id"),
        }
        report["gates"] = gates
        report["task_id"] = task_id
        report["run_id"] = manifest["run_id"]
        report["status"] = (
            "pass"
            if result.status == "success"
            and all(gate.get("status") == "pass" for gate in gates.values())
            and metric.get("task_official_correct") is True
            and metric.get("task_strict_correct") is True
            else "fail"
        )
        task_reports.append(report)
        all_state_diffs.extend(
            {"task_id": task_id, **item}
            for item in report.get("state_schema_diff", [])
        )
        all_resolutions.extend(
            {"task_id": task_id, **item}
            for item in report.get("answer_binding_resolution", [])
        )
        all_overrides.extend(
            {"task_id": task_id, **item}
            for item in report.get("contract_override_audit", [])
        )
        comparison_tasks.append(
            {
                "task_id": task_id,
                "previous_run_id": previous_runs.get(task_id, ""),
                "current_run_id": manifest["run_id"],
                "execution_status": result.status,
                "strict_gate": report["status"],
                "official_correct": metric.get("task_official_correct", False),
                "strict_correct": metric.get("task_strict_correct", False),
            }
        )

    mechanism = _non_empty_exclusion_mechanism()
    overall = (
        all(item["status"] == "pass" for item in task_reports)
        and mechanism["status"] == "pass"
    )
    created_at = datetime.now(timezone.utc).isoformat()
    strict_report = {
        "strict_schema_version": "1.0",
        "created_at": created_at,
        "run_id": manifest["run_id"],
        "task_ids": sorted(EXPECTED_TASKS),
        "status": "pass" if overall else "fail",
        "tasks": task_reports,
        "non_empty_exclusions_mechanism": mechanism,
    }
    _write_new(args.run_dir / "strict_consistency_report.json", strict_report)
    _write_new(args.run_dir / "state_schema_diff.json", all_state_diffs)
    _write_new(args.run_dir / "answer_binding_resolution.json", all_resolutions)
    _write_new(args.run_dir / "contract_override_audit.json", all_overrides)
    _write_new(args.run_dir / "non_empty_exclusions_mechanism_test.json", mechanism)
    _write_new(
        args.run_dir / "four_task_rerun.json",
        {
            "created_at": created_at,
            "run_id": manifest["run_id"],
            "config": config,
            "code": manifest.get("code", {}),
            "data_manifest": manifest.get("data_manifest", {}),
            "tasks": comparison_tasks,
            "batch_metrics": batch_metrics,
            "status": "pass" if overall else "fail",
        },
    )
    comparison = {
        "created_at": created_at,
        "run_id": manifest["run_id"],
        "overall_status": "pass" if overall else "fail",
        "note": "Previous results were assembled from latest successful traces; current results come from one fresh frozen run.",
        "tasks": comparison_tasks,
    }
    markdown_lines = [
        "# FlowAgent 4.2 Strict 前后对比",
        "",
        f"- 当前统一 Run：`{manifest['run_id']}`",
        f"- 总体状态：`{comparison['overall_status']}`",
        "- 说明：上一版展示按任务挑选最新成功 Trace；本次四题来自同一全新冻结 Run。",
        "",
        "| 任务 | 上一版 Run | 本次 Run | 执行 | G1-G8 | Official | Strict |",
        "|---|---|---|---|---|---:|---:|",
    ]
    for item in comparison_tasks:
        markdown_lines.append(
            "| {task_id} | {previous_run_id} | {current_run_id} | "
            "{execution_status} | {strict_gate} | {official_correct} | "
            "{strict_correct} |".format(**item)
        )
    (args.run_dir / "before_after_summary.md").write_text(
        "\n".join(markdown_lines) + "\n", encoding="utf-8"
    )
    (args.run_dir / "before_after_summary.html").write_text(
        _before_after_html(comparison), encoding="utf-8"
    )
    print(f"Strict report: {args.run_dir / 'strict_consistency_report.json'}")
    print(f"Overall strict status: {'pass' if overall else 'fail'}")
    return 0 if overall else 1


if __name__ == "__main__":
    raise SystemExit(main())
