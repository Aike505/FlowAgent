"""Adapt execution results to the downloaded upstream evaluators."""
from __future__ import annotations

from collections import Counter, defaultdict
from functools import cache
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import ModuleType
from typing import Any, Sequence

from experiments.benchmarks.download import DATA_ROOT, DATASETS, PROJECT_ROOT, validate_pinned_checkout
from experiments.metrics import ANSWER_EQUIVALENCE_POLICY, _execution_success, compare_answer
from experiments.runners.schemas import EvalSpec, ResultSpec, ResultStatus


DEFAULT_EVALUATOR_DIR = PROJECT_ROOT / DATA_ROOT / DATASETS["infiagent"].evaluator_dir
ANSWER_PATTERN = re.compile(r"@(\w+)\[(.*?)\]")


def load_evaluate(
    benchmark: str,
    results: Sequence[ResultSpec],
    eval_specs: Sequence[EvalSpec],
    *,
    data_root: Path = PROJECT_ROOT / DATA_ROOT,
    project_root: Path = PROJECT_ROOT,
    run_dir: Path | None = None,
    evaluator_python: str | None = None,
) -> dict[str, Any]:
    """Locate the local official evaluator and score the supplied predictions."""
    source = DATASETS[benchmark]
    directory = data_root / source.evaluator_dir
    if benchmark == "infiagent":
        return evaluate_infiagent(results, eval_specs, evaluator_dir=directory)
    if benchmark == "prepbench":
        return evaluate_prepbench(results, eval_specs, project_root=project_root,
                                  run_dir=run_dir, evaluator_dir=directory)
    if benchmark == "tablebench":
        validate_pinned_checkout(directory, source.evaluator_source)
        return evaluate_tablebench(results, eval_specs, evaluator_dir=directory, python=evaluator_python)
    validate_pinned_checkout(directory, source.source)
    if benchmark == "parrot":
        return evaluate_parrot(results, eval_specs, run_dir=run_dir, evaluator_dir=directory)
    return evaluate_statqa(results, eval_specs, evaluator_dir=directory)


def _infiagent_official_scores(directory: Path, labels: list, responses: list, concepts: dict) -> dict:
    # Isolated interpreter avoids conflicts with upstream's top-level utils package.
    program = """
import json, sys
import eval_closed_form as official
labels, responses, concepts = json.load(sys.stdin)
concepts = {int(key): value for key, value in concepts.items()}
rows = official.evaluate_responses(labels, responses)
print(json.dumps({
    "rows": rows,
    "accuracy_by_question": official.evaluate_accuracy_by_question(rows),
    "accuracy_by_sub_question": official.evaluate_accuracy_by_sub_question(rows),
    "accuracy_proportional_by_sub_question": official.evaluate_accuracy_proportional_by_sub_question_adjusted(rows),
    "concept_accuracy": official.analyze_concepts_accuracy(rows, concepts),
    "concept_count_accuracy": official.analyze_concepts_count_accuracy(rows, concepts)[0],
}))
"""
    completed = subprocess.run([sys.executable, "-X", "utf8", "-c", program],
                               cwd=directory, input=json.dumps([labels, responses, concepts]),
                               encoding="utf8", capture_output=True)
    if completed.returncode:
        raise RuntimeError(f"InfiAgent official evaluator failed: {completed.stderr.strip()}")
    return json.loads(completed.stdout)


def evaluate_infiagent(
    results: Sequence[ResultSpec],
    eval_specs: Sequence[EvalSpec],
    *, evaluator_dir: Path = DEFAULT_EVALUATOR_DIR,
) -> dict[str, Any]:
    """Evaluate with official metrics plus explicit coverage diagnostics.

    The three `official_*` metrics preserve the released evaluator's behavior:
    questions without a non-empty response are excluded from its denominator.
    Strict metrics additionally count all requested EvalSpecs so failed or
    missing runs cannot disappear silently.
    """

    result_by_id: dict[str, ResultSpec] = {}
    for result in results:
        if result.task_id in result_by_id:
            raise ValueError(f"Duplicate result for task_id={result.task_id}")
        result_by_id[result.task_id] = result

    labels = []
    responses = []
    concept_data = {}
    for idx, spec in enumerate(eval_specs):
        labels.append({"id": idx, "common_answers": spec.gold or []})
        concept_data[idx] = list(spec.evaluator_config.get("concepts", []))
        result = result_by_id.get(spec.task_id)
        if result and result.status == ResultStatus.SUCCESS.value and result.answer is not None:
            responses.append({"id": idx, "response": str(result.answer)})
    official = _infiagent_official_scores(evaluator_dir, labels, responses, concept_data)
    official_rows = {row["id"]: row for row in official.pop("rows")}
    task_metrics: list[dict[str, Any]] = []
    strict_correct = 0
    normalized_correct = 0
    normalized_sub_correct = 0
    strict_sub_correct = 0
    strict_sub_total = 0
    concept_counts: dict[str, dict[str, int]] = defaultdict(lambda: {"correct": 0, "total": 0})
    concept_size_counts: dict[int, dict[str, int]] = defaultdict(lambda: {"correct": 0, "total": 0})

    for idx, spec in enumerate(eval_specs):
        result = result_by_id.get(spec.task_id)
        label_answers = {str(name): str(value) for name, value in (spec.gold or [])}
        strict_sub_total += len(label_answers)
        response_text = ""
        if result and result.status == ResultStatus.SUCCESS.value and result.answer is not None:
            response_text = str(result.answer)

        official_row = official_rows.get(idx, {})
        extracted = official_row.get("predicted_answers", {})
        tolerance = float(spec.evaluator_config.get("numeric_abs_tolerance", 1e-6))
        correctness = official_row.get("correctness", dict.fromkeys(label_answers, False))
        is_correct = bool(correctness) and all(correctness.values())
        equivalence = {name: compare_answer(extracted.get(name), value, name, tolerance)
                       for name, value in label_answers.items()}
        for name in label_answers:
            values = {value for key, value in ANSWER_PATTERN.findall(response_text) if key == name}
            if len(values) > 1:
                equivalence[name] = {"correct": False, "reason": "conflicting_duplicate_tag"}
        normalized = bool(equivalence) and all(item["correct"] for item in equivalence.values())
        normalized_correct += int(normalized)
        normalized_sub_correct += sum(item["correct"] for item in equivalence.values())
        strict_sub_correct += sum(correctness.values())
        strict_correct += int(is_correct)

        concepts = [str(item) for item in spec.evaluator_config.get("concepts", [])]
        for concept in concepts:
            concept_counts[concept]["total"] += 1
            concept_counts[concept]["correct"] += int(is_correct)
        concept_size_counts[len(concepts)]["total"] += 1
        concept_size_counts[len(concepts)]["correct"] += int(is_correct)

        task_metrics.append(
            {
                "task_id": spec.task_id,
                "task_execution_status": (
                    result.status if result is not None else ResultStatus.ERROR.value
                ),
                "non_empty_response": bool(response_text),
                "task_official_correct": bool(response_text) and is_correct,
                "task_strict_correct": is_correct,
                "task_normalized_correct": normalized,
                "answer_equivalence": equivalence,
                "sub_question_correctness": correctness,
                "correct_sub_questions": int(sum(correctness.values())),
                "total_sub_questions": int(len(correctness)),
            }
        )

    evaluated = len(official_rows)
    requested = len(eval_specs)
    batch_metrics = {
        "counts": {
            "requested": requested,
            "result_records": len(results),
            "non_empty_responses": evaluated,
            "missing_or_failed": requested - evaluated,
        },
        "coverage": round(evaluated / requested, 6) if requested else 0.0,
        "official_accuracy_by_question": official["accuracy_by_question"],
        "strict_accuracy_by_question": round(strict_correct / requested, 4)
        if requested
        else 0.0,
        "normalized_accuracy_by_question": round(normalized_correct / requested, 4) if requested else 0.0,
    }
    return {
        "benchmark": "infiagent",
        "evaluator": {
            "name": "official_closed_form",
            "source": "InfiAgent/InfiAgent examples/DA-Agent/eval_closed_form.py",
            "numeric_abs_tolerance": 1e-6,
            "normalization_policy": ANSWER_EQUIVALENCE_POLICY,
            "strict_reference_metrics_preserved": True,
            "primary_answer_metric": "strict_accuracy_by_question",
        },
        "counts": {
            "requested": requested,
            "result_records": len(results),
            "non_empty_responses": evaluated,
            "missing_or_failed": requested - evaluated,
        },
        "coverage": round(evaluated / requested, 6) if requested else 0.0,
        **{f"official_{name}": value for name, value in official.items()},
        "strict_accuracy_by_question": round(strict_correct / requested, 4) if requested else 0.0,
        "strict_accuracy_by_sub_question": round(strict_sub_correct / strict_sub_total, 4)
        if strict_sub_total
        else 0.0,
        "normalized_accuracy_by_question": round(normalized_correct / requested, 4) if requested else 0.0,
        "normalized_accuracy_by_sub_question": round(normalized_sub_correct / strict_sub_total, 4) if strict_sub_total else 0.0,
        "strict_concept_accuracy": {
            name: round(value["correct"] / value["total"], 4)
            for name, value in sorted(concept_counts.items())
            if value["total"]
        },
        "strict_concept_count_accuracy": {
            str(size): round(value["correct"] / value["total"], 4)
            for size, value in sorted(concept_size_counts.items())
            if value["total"]
        },
        "task_metrics": task_metrics,
        "batch_metrics": batch_metrics,
    }


def _load_evaluator(evaluator_dir: Path) -> type:
    path_key = hashlib.sha256(str(evaluator_dir.resolve()).encode("utf-8")).hexdigest()[:12]
    package_name = f"_flowagent_prepbench_official_evaluate_{path_key}"
    module: ModuleType | None = sys.modules.get(package_name)
    if module is None:
        init_path = evaluator_dir / "__init__.py"
        spec = importlib.util.spec_from_file_location(
            package_name,
            init_path,
            submodule_search_locations=[str(evaluator_dir)],
        )
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load official PrepBench evaluator: {evaluator_dir}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[package_name] = module
        spec.loader.exec_module(module)
    evaluator_module = importlib.import_module(f"{package_name}.evaluator")
    return evaluator_module.Evaluator


def _candidate_dir(workspace: Path) -> Path:
    result_dir = workspace / "result"
    return result_dir if result_dir.is_dir() else workspace


def _run_file(run_dir: Path | None, uri: str) -> Path | None:
    if run_dir is None:
        return None
    path = (run_dir / uri).resolve()
    return path if path.is_relative_to(run_dir.resolve()) and path.is_file() else None


def evaluate_prepbench(
    results: Sequence[ResultSpec],
    eval_specs: Sequence[EvalSpec],
    *,
    project_root: Path,
    run_dir: Path | None,
    evaluator_dir: Path,
) -> dict[str, Any]:
    """Run the pinned official PrepBench evaluator without exposing GT to methods."""

    Evaluator = _load_evaluator(evaluator_dir)
    result_ids = [item.task_id for item in results]
    eval_ids = [item.task_id for item in eval_specs]
    if len(result_ids) != len(set(result_ids)):
        raise ValueError("Duplicate ResultSpec.task_id values are not allowed")
    if len(eval_ids) != len(set(eval_ids)):
        raise ValueError("Duplicate EvalSpec.task_id values are not allowed")
    result_by_id = {item.task_id: item for item in results}
    task_reports: list[dict[str, Any]] = []
    error_types: Counter[str] = Counter()

    for eval_spec in eval_specs:
        result = result_by_id.get(eval_spec.task_id)
        report: dict[str, Any] = {
            "task_id": eval_spec.task_id,
            "official_id": eval_spec.evaluator_config["official_id"],
            "passed": False,
            "errors": [],
        }
        if result is None:
            report["errors"] = [{"error_type": "MISSING_RESULT", "message": "No result row"}]
        elif result.status != ResultStatus.SUCCESS.value:
            report["errors"] = [
                {
                    "error_type": "RESULT_STATUS",
                    "message": f"Result status is {result.status}",
                }
            ]
        elif run_dir is None:
            report["errors"] = [
                {"error_type": "MISSING_WORKSPACE", "message": "Run workspace is unavailable"}
            ]
        else:
            gt_dir = (project_root / eval_spec.evaluator_config["gold_dir"]).resolve()
            config_path = (project_root / eval_spec.evaluator_config["config_path"]).resolve()
            workspace = (run_dir / result.workspace).resolve() if result.workspace else None
            if workspace and workspace.is_relative_to(run_dir.resolve()) and workspace.is_dir():
                report.update(Evaluator(str(gt_dir), str(_candidate_dir(workspace)), str(config_path)).run())
            else:
                # The FlowAgent runner persists result_file artifacts without a workspace reference.
                with TemporaryDirectory(prefix="prepbench-evaluate-") as directory:
                    candidate = Path(directory)
                    for artifact in result.artifacts:
                        if artifact.kind != "result_file":
                            continue
                        path = _run_file(run_dir, artifact.uri)
                        name = artifact.metadata.get("required_name")
                        destination = (candidate / name).resolve() if isinstance(name, str) else None
                        if path and destination and destination.is_relative_to(candidate.resolve()) and destination != candidate:
                            destination.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copyfile(path, destination)
                    report.update(Evaluator(str(gt_dir), directory, str(config_path)).run())

        for error in report.get("errors", []):
            error_types[str(error.get("error_type", "UNKNOWN"))] += 1
        task_reports.append(report)

    passed = sum(bool(item.get("passed")) for item in task_reports)
    return {
        "evaluator": "official_prepbench_evaluator",
        "mode": "clarified",
        "task_count": len(task_reports),
        "passed_task_count": passed,
        "accuracy": passed / len(task_reports) if task_reports else 0.0,
        "error_types": dict(sorted(error_types.items())),
        "task_reports": task_reports,
    }


def evaluate_tablebench(
    results: Sequence[ResultSpec],
    eval_specs: Sequence[EvalSpec],
    *,
    evaluator_dir: Path,
    python: str | None = None,
) -> dict[str, Any]:
    """Use upstream metrics for text tasks under TableBench's subtype policy."""
    result_by_id = {item.task_id: item for item in results}
    rows = []
    for spec in eval_specs:
        config = spec.evaluator_config
        result = result_by_id.get(spec.task_id)
        prediction = str(result.answer) if result and result.status == ResultStatus.SUCCESS.value and result.answer is not None else ""
        metric = "EM"
        if config["qtype"] == "DataAnalysis":
            subtype = config["qsubtype"]
            if subtype in {"CorrelationAnalysis", "TrendForecasting", "StatisticalAnalysis"}:
                metric = "EM_with_error_10"
            elif subtype != "ImpactAnalysis":
                metric = "ROUGE-L"
        rows.append({"task_id": spec.task_id, "qtype": config["qtype"], "metric": metric,
                     "prediction": prediction, "reference": str(spec.gold)})

    program = """
import json, sys
from metrics.qa_metrics import QAMetric
rows = json.load(sys.stdin)
metric = QAMetric()
scores = [metric.compute(references=[row["reference"]], predictions=[row["prediction"]])[row["metric"]]
          if row["prediction"].strip() else 0 for row in rows]
print(json.dumps(scores))
"""
    completed = subprocess.run([python or sys.executable, "-X", "utf8", "-c", program],
                               cwd=evaluator_dir, input=json.dumps(rows), encoding="utf8", capture_output=True)
    if completed.returncode:
        raise RuntimeError(f"TableBench official evaluator failed. See benchmarks/DATASETS.md. {completed.stderr.strip()}")
    scores = json.loads(completed.stdout.splitlines()[-1])
    per_task = [{"task_id": row["task_id"], "qtype": row["qtype"], "metric": row["metric"], "score": score}
                for row, score in zip(rows, scores, strict=True)]
    return {
        "evaluator": "tablebench_upstream_qa_metrics",
        "scope": "non_visualization",
        "evaluated": len(rows),
        "non_empty_responses": sum(bool(row["prediction"].strip()) for row in rows),
        "text_task_mean_score": round(sum(scores) / len(scores), 2) if scores else None,
        "per_task": per_task,
    }


def _upstream_json(evaluator_dir: Path, program: str, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    completed = subprocess.run([sys.executable, "-X", "utf8", "-c", program], cwd=evaluator_dir,
                               input=json.dumps(rows, ensure_ascii=False), encoding="utf-8",
                               capture_output=True, check=False)
    if completed.returncode:
        raise RuntimeError(f"Upstream scorer failed at {evaluator_dir}: {completed.stderr.strip()}")
    return json.loads(completed.stdout.splitlines()[-1])


# Only direct counterparts with matching operator intent are mapped. OA is N/A
# when a predicted operator has no verified counterpart in the PARROT vocabulary.
PARROT_FLOWDSL_OPERATORS = {
    "cast_column_types": "cast", "drop_missing_rows": "dropna", "filter_rows": "filter",
    "groupby_aggregate": "groupby", "join_tables": "join", "rename_columns": "rename",
    "select_columns": "select", "sort_by": "sort", "top_k": "topk", "union_tables": "union",
}


@cache
def _parrot_flowdsl_parser():
    from lark import Lark
    from flowagent.core.dsl.grammar import DSL_GRAMMAR

    return Lark(DSL_GRAMMAR, parser="lalr")


def _parrot_operators(result: ResultSpec, run_dir: Path | None) -> tuple[set[str] | None, list[str]]:
    native = result.trace.get("parrot_operators")
    if isinstance(native, list) and all(isinstance(name, str) and name for name in native):
        return set(native), []
    artifact = next((item for item in result.artifacts if item.kind == "flowdsl"), None)
    path = _run_file(run_dir, artifact.uri) if artifact else None
    if path is None:
        return None, []

    from lark.exceptions import UnexpectedInput

    try:
        tree = _parrot_flowdsl_parser().parse(path.read_text(encoding="utf-8"))
    except UnexpectedInput:
        return None, []
    invoked = {str(run.children[1]) for run in tree.find_data("run_stmt")}
    names = {str(call.children[0]) for flow in tree.find_data("flow_definition")
             if str(flow.children[0]) in invoked for call in flow.find_data("op")}
    unmapped = sorted(names - PARROT_FLOWDSL_OPERATORS.keys())
    return {PARROT_FLOWDSL_OPERATORS[name] for name in names if name in PARROT_FLOWDSL_OPERATORS}, unmapped


def _parrot_candidate(result: ResultSpec, name: str, run_dir: Path | None) -> Path | None:
    for artifact in result.artifacts:
        if artifact.kind == "result_file" and artifact.metadata.get("required_name") == name:
            return _run_file(run_dir, artifact.uri)
    if result.workspace:
        for subdir in ("result", ""):
            path = _run_file(run_dir, str(Path(result.workspace) / subdir / name))
            if path:
                return path
    return None


def evaluate_parrot(
    results: Sequence[ResultSpec], eval_specs: Sequence[EvalSpec], *, run_dir: Path | None, evaluator_dir: Path,
) -> dict[str, Any]:
    result_by_id = {item.task_id: item for item in results}
    rows, comparisons = [], []
    for spec in eval_specs:
        result = result_by_id.get(spec.task_id)
        selected_ops, unmapped = _parrot_operators(result, run_dir) if result else (None, [])
        reference_ops = {step["op"] for step in spec.gold}
        row = {"task_id": spec.task_id, "difficulty": spec.evaluator_config["difficulty"], "correct": False,
               "program_valid": bool(result and _execution_success(result)),
               "operator_accuracy": (len(selected_ops & reference_ops) / len(reference_ops)
                                     if selected_ops is not None and not unmapped and reference_ops else None),
               "unmapped_operators": unmapped, "evaluation_error": ""}
        rows.append(row)
        if result is None or result.status != ResultStatus.SUCCESS.value:
            row["evaluation_error"] = "missing_result" if result is None else f"result_{result.status}"
            continue
        candidate = _parrot_candidate(result, spec.evaluator_config["required_name"], run_dir)
        if not candidate:
            row["evaluation_error"] = "missing_output_csv"
            continue
        comparisons.append((row, {"candidate": str(candidate), "target": spec.private_assets[0]}))

    program = """
import json, sys
import pandas as pd
from src.agents.executor import ExecutorAgent
output = []
for row in json.load(sys.stdin):
    target = pd.read_csv(row['target'])
    try:
        candidate = pd.read_csv(row['candidate'])
        correct, error = ExecutorAgent.validate(candidate, target)
        output.append({'correct': bool(correct), 'evaluation_error': error or ''})
    except (ValueError, TypeError, OSError) as exc:
        output.append({'correct': False, 'evaluation_error': f'{type(exc).__name__}: {exc}'})
print(json.dumps(output))
"""
    if comparisons:
        outcomes = _upstream_json(evaluator_dir, program, [item for _, item in comparisons])
        for (row, _), outcome in zip(comparisons, outcomes, strict=True):
            row.update(outcome)

    def summarize(items):
        operator_scores = [row["operator_accuracy"] for row in items if row["operator_accuracy"] is not None]
        return {"task_count": len(items), "EA": sum(row["correct"] for row in items) / len(items) if items else None,
                "PV": sum(row["program_valid"] for row in items) / len(items) if items else None,
                "OA": sum(operator_scores) / len(operator_scores) if operator_scores else None,
                "OA_scored_tasks": len(operator_scores)}

    by_difficulty = defaultdict(list)
    for row in rows:
        by_difficulty[row["difficulty"]].append(row)
    return {"evaluator": "parrot_upstream_table_comparator", **summarize(rows),
            "by_difficulty": {key: summarize(items) for key, items in by_difficulty.items()}, "per_task": rows}


def evaluate_statqa(
    results: Sequence[ResultSpec], eval_specs: Sequence[EvalSpec], *, evaluator_dir: Path,
) -> dict[str, Any]:
    result_by_id = {item.task_id: item for item in results}
    rows = []
    for spec in eval_specs:
        result = result_by_id.get(spec.task_id)
        answer = result.answer if result and result.status == ResultStatus.SUCCESS.value else None
        rows.append({"task_id": spec.task_id, "category": spec.evaluator_config["category"],
                     "difficulty": spec.evaluator_config["difficulty"], "gold": spec.gold,
                     "answer": json.dumps(answer, ensure_ascii=False) if isinstance(answer, dict) else str(answer or "")})

    program = """
import json, sys
from analyze_model_answer import compare_and_count_answer_row, model_answer_score_policy
from utils import extract_json_answer
output = []
for row in json.load(sys.stdin):
    extracted = extract_json_answer(row['answer'])
    policy_row = {field + '_comparison_result': compare_and_count_answer_row(field, extracted, row['gold'])
                  for field in ('columns', 'methods')}
    scores = {field + '_correct': bool(model_answer_score_policy(policy_row, field))
              for field in ('columns', 'methods')}
    error = 'missing_answer' if not row['answer'].strip() else 'invalid_answer' if extracted == 'Invalid Answer' else ''
    output.append({'task_id': row['task_id'], 'category': row['category'], 'difficulty': row['difficulty'],
                   'correct': all(scores.values()), 'evaluation_error': error, **scores})
print(json.dumps(output))
"""
    scored = _upstream_json(evaluator_dir, program, rows) if rows else []

    def summarize(items):
        return {"task_count": len(items), **{
            metric: sum(row[field] for row in items) / len(items) if items else None
            for metric, field in (("columns_accuracy", "columns_correct"), ("methods_accuracy", "methods_correct"),
                                  ("joint_accuracy", "correct"))}}

    by_category = defaultdict(list)
    for row in scored:
        by_category[row["category"]].append(row)
    return {"evaluator": "statqa_upstream_selection_scorer", **summarize(scored),
            "by_category": {key: summarize(items) for key, items in by_category.items()}, "per_task": scored}
