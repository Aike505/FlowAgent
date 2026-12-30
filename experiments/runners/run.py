from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import random
import sys
import tempfile
import shutil
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import yaml

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.benchmarks.download import DATASETS, PROJECT_ROOT
from experiments.benchmarks.load_datasets import create_benchmark, sha256_file
from experiments.runners.registry import METHODS, create_method
from experiments.runners.schemas import ResultSpec, ResultStatus, RunConfig
from experiments.runners.store import RunStore, stage_status
from experiments.runners.task_logging import run_logging, task_scope
from experiments.metrics import build_protocol_metrics
from experiments.runners.selection import filter_selected, normalize_task_ids
from experiments.baselines.base import RunContext
from experiments.runners.controls import apply_protocol_controls
from flowagent.core.trace import TraceConfig
from flowagent.utils.logger import MODEL_OUTPUT_CAPTURE, logger
from flowagent.utils.model_evidence import EVIDENCE_DIR
import json


def _load_config(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one method over an official benchmark dataset")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--benchmark", choices=sorted(DATASETS), default=None)
    parser.add_argument("--method", choices=sorted(METHODS), default=None)
    parser.add_argument("--split", default=None)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--runs-root", type=Path, default=None)
    parser.add_argument(
        "--parallel", type=int, choices=range(1, 11), default=10,
        help="Concurrent task workers (1-10, default: 10); use 1 for serial execution",
    )
    parser.add_argument("--run-id", type=str, default=None, help="Optional explicit unique run directory name")
    parser.add_argument(
        "--select", nargs="+", action="append", default=[],
        help="Select multiple task IDs (or numeric InfiAgent IDs); e.g. --select 0 2 5",
    )
    parser.add_argument(
        "--enforce-protocol",
        action="store_true",
        help="Apply frozen eligibility/applicability protocol. Off by default for ordinary runs.",
    )
    parser.add_argument(
        "--task-id",
        action="append",
        default=[],
        help="Optional exact TaskSpec id; repeat to run multiple selected tasks.",
    )
    return parser.parse_args()


def _safe_run(method, task, context: RunContext) -> ResultSpec:
    with task_scope(task.task_id):
        token = MODEL_OUTPUT_CAPTURE.set(True)
        evidence_token = EVIDENCE_DIR.set(context.details_dir)
        try:
            return _safe_run_task(method, task, context)
        finally:
            MODEL_OUTPUT_CAPTURE.reset(token)
            EVIDENCE_DIR.reset(evidence_token)


def _materialize_inputs(task, directory: Path):
    inputs = []
    for item in task.inputs:
        if item._inline_table is not None:
            target = directory / item.path
            target.parent.mkdir(parents=True, exist_ok=True)
            columns, rows = item._inline_table
            with target.open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(columns)
                writer.writerows(rows)
            item = replace(item, _uri=target.as_posix(), _sha256=sha256_file(target), _inline_table=None)
        elif not (PROJECT_ROOT / item.uri).resolve().is_relative_to(PROJECT_ROOT):
            target = directory / item.path
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item.uri, target)
            item = replace(item, _uri=target.as_posix())
        inputs.append(item)
    return type(task)(benchmark=task.benchmark, task_id=task.task_id, split=task.split,
                      instruction=task.instruction, inputs=tuple(inputs), output=task.output,
                      metadata=task.metadata, schema_version=task.schema_version)


def _safe_run_task(method, task, context: RunContext) -> ResultSpec:
    try:
        if any(item._inline_table is not None or not (PROJECT_ROOT / item.uri).resolve().is_relative_to(PROJECT_ROOT)
               for item in task.inputs):
            scratch = PROJECT_ROOT / ".tmp"
            scratch.mkdir(exist_ok=True)
            with tempfile.TemporaryDirectory(prefix="benchmark_input_", dir=scratch) as directory:
                result = method.run(_materialize_inputs(task, Path(directory)), context)
        else:
            result = method.run(task, context)
        if result.task_id != task.task_id or result.benchmark != task.benchmark:
            raise ValueError("Method returned a result for a different task")
        if result.method != method.name:
            raise ValueError("Method returned an inconsistent method name")
        return result
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        return ResultSpec(
            benchmark=task.benchmark,
            task_id=task.task_id,
            method=method.name,
            status=ResultStatus.ERROR.value,
            error=str(exc),
        )


def main() -> int:
    args = parse_args()
    raw = _load_config(args.config)
    for key in ("benchmark", "method", "split", "limit", "seed"):
        value = getattr(args, key)
        if value is not None:
            raw[key] = value
    if not raw.get("benchmark") or not raw.get("method"):
        raise ValueError("benchmark and method are required, directly or through --config")
    if getattr(args, "data_root", None) is not None:
        raw["benchmark_config"] = {**(raw.get("benchmark_config") or {}), "data_root": str(args.data_root)}
    benchmark = create_benchmark(str(raw["benchmark"]), raw.get("benchmark_config"))
    if not raw.get("split"):
        raw["split"] = benchmark.default_split
    config = RunConfig.from_dict(raw)
    tasks = benchmark.load_tasks(config.split)
    enforce_protocol = bool(
        args.enforce_protocol
        or config.benchmark_config.get("enforce_protocol_v1_2", False)
    )
    protocol = apply_protocol_controls(
        tasks,
        benchmark=config.benchmark,
        method=config.method,
        split=config.split,
        enforce=enforce_protocol,
    )
    tasks = protocol.tasks
    selected_ids = normalize_task_ids(
        [*args.task_id, *(item for group in args.select for item in group)],
        config.benchmark,
    )
    tasks = filter_selected(tasks, selected_ids)
    if config.seed is not None:
        random.Random(config.seed).shuffle(tasks)
    if config.limit is not None:
        tasks = tasks[: config.limit]
    if not tasks:
        raise RuntimeError("No benchmark tasks selected")

    method = create_method(config.method, config.method_config)
    if config.method == "flowagent" and hasattr(method, "settings"):
        # 冻结运行时解析后的配置，避免之后修改 YAML 使旧运行不可复现。
        from dataclasses import asdict
        config = replace(config, method_config=asdict(method.settings))
    store = RunStore.create(
        config,
        task_ids=[task.task_id for task in tasks],
        data_source=benchmark.run_provenance(tasks),
        protocol_files=protocol.protocol_files,
        runs_root=args.runs_root,
        run_id=args.run_id,
    )
    # Workspaces are execution scratch space, not experiment results.
    # Keep them outside results/ and remove them after the run.
    temp_root = Path(tempfile.mkdtemp(prefix=f"{store.run_dir.name}_"))
    details_dir = store.run_dir / "details"
    context = RunContext(
        run_dir=store.run_dir,
        workspace_dir=temp_root,
        details_dir=details_dir,
        artifacts_dir=details_dir,
        traces_dir=details_dir,
        prompts_dir=details_dir,
        code_dir=details_dir,
        logs_dir=details_dir,
        trace_config=TraceConfig.from_dict(config.trace),
    )
    console = sys.stdout
    log_path = store.logs_dir
    aggregate_log = log_path / "events.log"
    print(f"run_id: {store.run_dir.name} | tasks: {len(tasks)} | parallel: {args.parallel}")
    print("task_id\tdsl_generated\tdsl_executable")
    try:
        with run_logging(log_path, aggregate_log_path=aggregate_log), ThreadPoolExecutor(max_workers=args.parallel) as executor:
            logger.info("[RUN_EVENT] {}", json.dumps({
                "stage": "run_started", "run_id": store.run_dir.name,
                "benchmark": config.benchmark, "method": config.method,
                "tasks": len(tasks), "parallel": args.parallel,
            }, ensure_ascii=False))
            futures = [executor.submit(_safe_run, method, task, context) for task in tasks]
            for future in as_completed(futures):
                result = future.result()
                store.append_prediction(result)
                safe_id = "".join(c if c.isalnum() or c in "-_." else "_" for c in result.task_id)
                dsl_file = details_dir / f"{safe_id}.flowdsl"
                dsl_text = dsl_file.read_text(encoding="utf-8") if dsl_file.exists() else ""
                stage = build_protocol_metrics([result], store.run_dir)["task_metrics"][0]
                logger.info("[RUN_EVENT] {}", json.dumps({
                    "stage": "task_completed", "task_id": result.task_id,
                    "status": result.status,
                    "dsl_generated": stage_status(stage["dsl_generated"]),
                    "dsl_executable": stage_status(stage["dsl_executable"]),
                    "dsl_excerpt": dsl_text[:420],
                    "dsl_chars": len(dsl_text),
                    "answer_excerpt": str(result.answer or "")[:300],
                    "error": str(result.error or "")[:300],
                    "usage": dict(result.usage or {}),
                }, ensure_ascii=False, default=str))
                line = (f"{result.task_id}\t{stage_status(stage['dsl_generated'])}\t"
                        f"{stage_status(stage['dsl_executable'])}")
                print(line, file=console, flush=True)
                print(line, flush=True)
        store.finalize()
    finally:
        shutil.rmtree(temp_root, ignore_errors=True)

    # Do not keep an empty detail directory.
    if details_dir.exists() and not any(details_dir.iterdir()):
        details_dir.rmdir()

    print(f"Completed run: {store.run_dir}")
    print(f"Logs: {log_path}")
    print(f"Run summary log: {aggregate_log}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
