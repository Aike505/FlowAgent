from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.benchmarks.load_datasets import create_benchmark
from experiments.runners.selection import normalize_task_ids
from experiments.runners.store import PROJECT_ROOT, RunStore, stage_status, write_csv
from experiments.metrics import build_protocol_metrics
from experiments.runners.analysis import analyze_tasks


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate frozen predictions without modifying them")
    location = parser.add_mutually_exclusive_group(required=True)
    location.add_argument("--run-dir", type=Path)
    location.add_argument("--run-id", type=str, help="Name under results/runs (or --runs-root)")
    parser.add_argument("--runs-root", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=None, help="Evaluate first N tasks from this run")
    parser.add_argument(
        "--select", nargs="+", action="append", default=[],
        help="Evaluate multiple task IDs or numeric IDs, e.g. --select 0 2 5",
    )
    parser.add_argument("--parallel", type=int, choices=range(1, 11), default=10,
                        help="Concurrent analysis calls (default: 10)")
    parser.add_argument("--no-llm-analysis", action="store_true",
                        help="Only run deterministic scoring; skip model diagnosis")
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace existing evaluation CSVs without modifying predictions")
    parser.add_argument("--evaluator-python", help="Python interpreter for the upstream TableBench evaluator.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be a positive integer")
    if args.run_id:
        # Reuse exactly the validation contract used when creating a run.
        import re
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", args.run_id):
            raise ValueError("Invalid --run-id")
    run_dir = (args.run_dir or (args.runs_root or PROJECT_ROOT / "results" / "runs") / args.run_id)
    store = RunStore(run_dir)
    manifest = store.verify_completed()
    config = store.load_run_config()

    frozen_ids = store.selected_task_ids()
    requested = normalize_task_ids(
        (task for group in args.select for task in group), config["benchmark"]
    )
    missing = set(requested) - set(frozen_ids)
    if missing:
        raise ValueError(
            "Selected IDs were not executed in this run: " + ", ".join(sorted(missing))
        )
    selected_ids = [item for item in frozen_ids if not requested or item in set(requested)]
    if args.limit is not None:
        selected_ids = selected_ids[:args.limit]
    if not selected_ids:
        raise RuntimeError("No task IDs selected for evaluation")
    selected = set(selected_ids)

    benchmark_config = {
        **config.get("benchmark_config", {}),
        "run_dir": str(store.run_dir),
    }

    if getattr(args, "evaluator_python", None):
        benchmark_config["evaluator_python"] = str(Path(args.evaluator_python).resolve())
    benchmark = create_benchmark(config["benchmark"], benchmark_config)
    results = [item for item in store.load_results() if item.task_id in selected]
    eval_specs = [
        item for item in benchmark.load_eval_specs(config["split"])
        if item.task_id in selected
    ]
    if {item.task_id for item in eval_specs} != selected or len(eval_specs) != len(selected):
        raise RuntimeError("The private EvalSpec set does not cover every selected task ID")
    if {item.task_id for item in results} != selected or len(results) != len(selected):
        raise RuntimeError("Frozen predictions do not cover every selected task ID")
    metrics = benchmark.evaluate(results, eval_specs)
    protocol_metrics = build_protocol_metrics(results, store.run_dir)
    partial = len(selected_ids) != len(frozen_ids)
    suffix = ""
    if partial:
        digest = hashlib.sha256("\n".join(sorted(selected_ids)).encode("utf-8")).hexdigest()[:10]
        suffix = f"_subset_{digest}"
    output_path = store.audit_path(f"metrics{suffix}.csv") if partial else store.run_dir / "metrics.csv"
    report_path = store.audit_path(f"task_metrics{suffix}.csv") if partial else store.run_dir / "task_metrics.csv"
    analysis_usage_path = store.audit_path(f"analysis_usage{suffix}.csv")
    if not args.overwrite and (output_path.exists() or report_path.exists()):
        raise FileExistsError("Evaluation CSV already exists; use --overwrite to re-evaluate")

    scores = {row["task_id"]: row for row in metrics.get(
        "task_metrics", metrics.get("per_task", metrics.get("task_reports", []))
    )}
    semantic_audits = {}
    format_audits = {}
    tasks = {}
    if config["benchmark"] == "infiagent":
        from experiments.metrics import audit_public_constraints
        from experiments.metrics import audit_answer_format
        tasks = {task.task_id: task for task in benchmark.load_tasks(config["split"])} if hasattr(benchmark, "load_tasks") else {}
        results_by_id = {item.task_id: item for item in results}
        for task_id in selected_ids:
            path = store.details_dir / f"{task_id}.json"
            detail = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
            semantic_audits[task_id] = audit_public_constraints(tasks[task_id].instruction, detail) if task_id in tasks else {"status": "not_checked", "checks": []}
            task = tasks.get(task_id)
            result = results_by_id.get(task_id)
            format_audits[task_id] = (audit_answer_format(str(result.answer or "") if result else "",
                str(task.metadata.get("source_format") or ""), task.output.names) if task else {"status": "not_checked"})
        metrics["known_constraint_filtered_accuracy"] = round(sum(
            bool(scores.get(task_id, {}).get("task_normalized_correct")) and semantic_audits[task_id]["status"] != "fail"
            for task_id in selected_ids) / len(selected_ids), 4)
        metrics["semantic_evidence_coverage"] = round(sum(audit["status"] != "not_checked" for audit in semantic_audits.values()) / len(selected_ids), 4)
        metrics["explicit_format_checked"] = sum(audit["status"] != "not_checked" for audit in format_audits.values())
        metrics["explicit_format_failures"] = sum(audit["status"] == "fail" for audit in format_audits.values())
        metrics["strict_and_format_pass"] = sum(
            bool(scores.get(task_id, {}).get("task_strict_correct")) and audit["status"] == "pass"
            for task_id, audit in format_audits.items())
    process_audit = None
    if config["method"] == "flowagent":
        from experiments.runners.flowagent_process import audit_flowagent_process
        if not tasks and hasattr(benchmark, "load_tasks"):
            tasks = {task.task_id: task for task in benchmark.load_tasks(config["split"])}
        process_audit = audit_flowagent_process(results, store.run_dir, tasks, scores)
        store.audit_path(f"dsl_process_audit{suffix}.json").write_text(
            json.dumps(process_audit, ensure_ascii=False, indent=2), encoding="utf-8")
        write_csv(store.audit_path(f"dsl_process_tasks{suffix}.csv"), process_audit["per_task"])
    stages = {row["task_id"]: row for row in protocol_metrics["task_metrics"]}
    diagnoses = {} if args.no_llm_analysis else analyze_tasks(
        store.run_dir, results, eval_specs, stages, scores, parallel=args.parallel
    )
    task_rows = []
    print("task_id\tdsl_generated\tdsl_executable\tanswer_evaluation")
    for task_id in selected_ids:
        stage = stages[task_id]
        score = scores.get(task_id, {})
        correct = score.get("task_strict_correct", score.get("correct", score.get("passed", score.get("task_normalized_correct"))))
        row = {
            "task_id": task_id,
            "dsl_generated": stage_status(stage["dsl_generated"]),
            "dsl_executable": stage_status(stage["dsl_executable"]),
            "execution": stage_status(stage["execution_success"]),
            "answer_evaluation": stage_status(correct),
        }
        if "score" in score:
            row.update(answer_metric=score["metric"], answer_score=score["score"])
        for field in ("columns_correct", "methods_correct", "program_valid", "operator_accuracy",
                      "unmapped_operators", "evaluation_error"):
            if field in score:
                row[field] = score[field]
        if "task_normalized_correct" in score:
            constraint = semantic_audits.get(task_id, {"status": "not_checked"})
            row.update(answer_evaluation_strict=stage_status(score.get("task_strict_correct")),
                       answer_evaluation_normalized=stage_status(score.get("task_normalized_correct")),
                       explicit_format=format_audits.get(task_id, {}).get("status", "not_checked"),
                       answer_strict_and_format=("fail" if not correct or format_audits.get(task_id, {}).get("status") == "fail"
                           else "pass" if format_audits.get(task_id, {}).get("status") == "pass" else "not_checked"),
                       semantic_constraints=constraint["status"],
                       answer_evaluation_known_constraints=stage_status(bool(score.get("task_normalized_correct")) and constraint["status"] != "fail"))
        diagnosis = diagnoses.get(task_id, {})
        row.update(llm_analysis=diagnosis.get("llm_analysis", ""),
                   analysis_status=diagnosis.get("analysis_status", "skipped"),
                   analysis_model=diagnosis.get("analysis_model", ""))
        task_rows.append(row)
        print("\t".join(str(row[key]) for key in ("task_id", "dsl_generated", "dsl_executable", "answer_evaluation")))
    write_csv(report_path, task_rows)
    if config["benchmark"] == "infiagent":
        store.audit_path(f"evaluation_audit{suffix}.json").write_text(json.dumps({
            "policy": metrics.get("evaluator", {}), "predictions_sha256": hashlib.sha256((store.run_dir / "predictions.jsonl").read_bytes()).hexdigest(),
            "answer_scores": list(scores.values()), "semantic_constraint_audits": semantic_audits,
            "explicit_format_audits": format_audits,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
    metadata = {"run_id": manifest["run_id"], "benchmark": config["benchmark"],
                "method": config["method"], "split": config["split"],
                "run_task_count": len(frozen_ids), "evaluated_task_count": len(selected_ids)}
    metric_rows = []
    def flatten(prefix, value):
        if isinstance(value, dict):
            for key, child in value.items():
                if key not in {"task_metrics", "per_task", "task_reports"}:
                    flatten(f"{prefix}.{key}", child)
        else:
            metric_rows.append({**metadata, "metric": prefix, "value": value})
    flatten("benchmark", metrics)
    flatten("protocol", protocol_metrics)
    if process_audit:
        flatten("flowagent_process", process_audit["metrics"])
    write_csv(output_path, metric_rows)
    if diagnoses:
        write_csv(analysis_usage_path, [
            {"task_id": task_id, **diagnosis["analysis_usage"],
             "wall_seconds": diagnosis["analysis_seconds"]}
            for task_id, diagnosis in diagnoses.items()
        ])
        for task_id, diagnosis in diagnoses.items():
            safe_id = "".join(c if c.isalnum() or c in "-_." else "_" for c in task_id)
            with (store.logs_dir / f"{safe_id}.analysis.log").open("a", encoding="utf-8") as handle:
                handle.write(f"[task_id={task_id}] status={diagnosis['analysis_status']} "
                             f"model={diagnosis['analysis_model']}\n{diagnosis['llm_analysis']}\n")
    elif analysis_usage_path.exists():
        analysis_usage_path.unlink()

    print(f"Evaluated {len(selected_ids)}/{len(frozen_ids)} tasks")
    print(f"Metrics: {output_path}")
    print(f"Task report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
