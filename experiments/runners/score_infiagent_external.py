"""Score externally executed DI/IFA/Datawise against exactly the same frozen EvalSpecs.

Uses only predictions.jsonl + canonical private eval_specs AFTER inference.
No LLM reformat; failures and missing IDs count as incorrect.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from experiments.benchmarks.load_datasets import InfiAgentBenchmark
from experiments.runners.schemas import ResultSpec, ResultStatus
from experiments.benchmarks.download import DATA_ROOT, PROJECT_ROOT


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False)
                             if isinstance(v, (dict, list, tuple)) else v
                             for k, v in row.items()})


def score(run_dir: Path, data_root: Path | None = None) -> dict:
    run_dir = Path(run_dir)
    config = json.loads((run_dir/"run_config.json").read_text(encoding="utf-8"))
    if config["benchmark"] != "infiagent":
        raise ValueError("Wrong benchmark")
    selection = json.loads((run_dir / "selection.json").read_text(encoding="utf-8"))
    predictions = [json.loads(line) for line in (run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(predictions) != len(selection):
        raise ValueError("Partial run: number of predictions differs from selected task count")
    if len({r["task_id"] for r in predictions}) != len(selection) or set(selection) != {r["task_id"] for r in predictions}:
        raise ValueError("Prediction IDs differ from frozen task selection")
    if any(r["method"] != config["method"] for r in predictions):
        raise ValueError("Mixed methods")
    benchmark = InfiAgentBenchmark({"data_root": data_root or config.get("data_root") or PROJECT_ROOT / DATA_ROOT})
    specs = {spec.task_id: spec for spec in benchmark.load_eval_specs("dev")}
    if any(i not in specs for i in selection):
        raise ValueError("Missing canonical evaluator IDs")
    results = [
        ResultSpec(
            benchmark="infiagent", task_id=x["task_id"], method=config["method"],
            # A format-error with partial valid tags is still a partial answer
            # for PASQ/UASQ, but never a whole-task success if tags are missing.
            status=ResultStatus.SUCCESS.value if x.get("answer") else ResultStatus.ERROR.value,
            answer=x.get("answer") or None, error=x.get("error") or None,
        )
        for x in predictions
    ]
    outcome = benchmark.evaluate(results, [specs[x] for x in selection])
    task_metrics = outcome.pop("task_metrics")
    # Partial-tag responses must remain visible to PASQ/UASQ, but a partially
    # formatted answer is NOT a fully successful baseline execution. Keep the
    # actual adapter status alongside the evaluator's accepted-answer status.
    raw_by_id = {row["task_id"]: row for row in predictions}
    for row in task_metrics:
        source = raw_by_id[row["task_id"]]
        row["baseline_adapter_status"] = source["status"]
        row["baseline_complete_format"] = source["status"] == "success"

    (run_dir/"metrics.json").write_text(json.dumps(outcome, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_csv(run_dir/"task_metrics.csv", task_metrics)
    adapter_status_counts = {
        status: sum(row["status"] == status for row in predictions)
        for status in ("success", "format_error", "error")
    }
    summary = {
        "run_id":config["run_id"], "method":config["method"],
        "baseline_adapter_status_counts": adapter_status_counts,
        "requested":len(selection),
        "coverage":outcome["coverage"],
        "strict_ABQ":outcome["strict_accuracy_by_question"],
        "official_ABQ_nonempty":outcome["official_accuracy_by_question"],
        "strict_UASQ":outcome["strict_accuracy_by_sub_question"],
        "official_PASQ_nonempty":outcome["official_accuracy_proportional_by_sub_question"],
    }
    report = "\n".join([
        f"# InfiAgent 统一评分：{config['run_id']}", "",
        f"- 方法：{config['method']}",
        f"- 选中任务：{len(selection)}",
        "- 评分器：与 FlowAgent 一致的 InfiAgent official closed-form evaluator；无额外 LLM reformat",
        "- 所有选中 ID 均在严格分母中；代码成功不代表答案正确",
        "- 外部代码智能体的 FlowDSL 指标：N/A（不参与失败计数）",
        f"- 适配器原始状态：{adapter_status_counts}（成功/格式不完整/异常）",
        "",
        "| 指标 | 分数 |", "|---|---:|",
        f"| Strict ABQ | {summary['strict_ABQ']:.4f} |",
        f"| Coverage | {summary['coverage']:.4f} |",
        f"| Strict UASQ | {summary['strict_UASQ']:.4f} |",
        f"| Official ABQ（仅非空回答） | {summary['official_ABQ_nonempty']:.4f} |",
        f"| Official PASQ（仅非空回答） | {summary['official_PASQ_nonempty']:.4f} |",
        "",
        "**解释**：上述为本地实验数值，仅当本次 run 确实执行并生成冻结 predictions 时有效；方法之间还需检查模型/提示输入/执行预算。"
    ])+"\n"
    (run_dir/(config["run_id"]+".md")).write_text(report, encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument("--run-dir",type=Path,required=True)
    p.add_argument("--data-root",type=Path,default=None)
    a=p.parse_args(argv)
    score(a.run_dir,a.data_root)
    return 0

if __name__=="__main__":
    raise SystemExit(main())
