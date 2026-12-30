"""Evaluate the Direct-O-Stat selection stage on one public StatQA task."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from dotenv import load_dotenv

from experiments.benchmarks.load_datasets import create_benchmark
from experiments.runners.pilots.grammar_pilot import retrieval_diagnostics, run_arm, write_json
from experiments.runners.schemas import ResultSpec
from flowagent.core.operator_retrieval.operator_selector import OperatorSelector
from flowagent.core.table_summary import get_table_summary, planning_schema, serialize_table_summary
from flowagent.core.task_planning.category_planner import CategoryPlanner
from flowagent.library.library_loader_local import OPERATOR_ROOT_DIR, load_library
from flowagent.utils.llm_caller import ModelClient
from flowagent.core.trace.run_record import record, digest


ROOT = Path(__file__).resolve().parents[3]
METHOD = "direct-o-stat"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("mini", "full"), default="mini")
    parser.add_argument("--task-id", default="statqa-mini-7")
    parser.add_argument("--data-root", type=Path, default=ROOT / "experiments/benchmarks/data")
    parser.add_argument("--env-file", type=Path, default=ROOT / ".env")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    load_dotenv(args.env_file, override=True)
    with record(output / "manifest.json", args.task_id, "statqa_direct_o_stat", vars(args)) as run:
        return _run(args, output, run)


def _run(args, output, run):
    benchmark = create_benchmark("statqa", {"data_root": str(args.data_root), "run_dir": str(output)})
    # Read only public task data until the prediction has been saved.
    task = next(item for item in benchmark.load_tasks(args.split) if item.task_id == args.task_id)
    table = pd.read_csv(task.inputs[0].uri)
    summary = get_table_summary(table, "table")
    schema = {"table": planning_schema(summary, "contract.table")}
    context = serialize_table_summary(summary)
    registry = OPERATOR_ROOT_DIR / "default" / "registry.yaml"
    run["registry_sha256"] = digest(registry)
    _, _, operators = load_library(registry)
    cards = {name: {"card": entry["card"]} for name, entry in operators.items()}
    model = ModelClient(max_retries=0)
    goal = (task.metadata["question"] + "\nPublic StatQA column metadata:\n"
            + json.dumps(task.metadata["column_metadata"], ensure_ascii=False)
            + "\nThis is a statistical method selection task, not a calculation. "
            "Plan exactly one statistical capability step on the input table, identifying the "
            "task family and relevant columns (including control or strata if specified). "
            "Do not plan target tests, answer generation, or separate steps for alternative methods.")
    report = {"task_id": task.task_id, "method": METHOD, "evaluation_scope": "selection_only",
              "model": model.llm_conf.model, "embedding_model": model.embed_conf.model,
              "registry": str(registry.relative_to(ROOT)), "status": "error", "stage": "planning",
              "provenance": benchmark.run_provenance([task])}
    started = time.perf_counter()
    answer = None
    try:
        planner = CategoryPlanner(model)
        capabilities = planner.plan_capabilities(goal, schema, context,
                                                sorted({entry["card"]["category"] for entry in cards.values()}), operator_catalog=cards,
                                                statistics=True)
        steps = planner.selection_steps(capabilities)
        write_json(output / "planning.json", {"instruction": task.instruction, "summary": summary,
                                               "steps": steps, "attempt": planner.last_attempt})
        if len(steps) != 1 or not steps[0].get("statistical_task"):
            raise ValueError("Expected one statistical capability step")
        report["stage"] = "retrieval"
        selector = OperatorSelector(cards, model, retrieval_mode="card_similarity")
        selector.card_grounded_only = True
        selector.allow_json_repair = False
        queries = list(dict.fromkeys(step["capability"] for step in steps))
        vectors = model.embed(queries)
        if len(vectors) != len(queries):
            raise ValueError("Incomplete query embeddings")
        selector._query_vectors = dict(zip(queries, np.asarray(vectors, dtype=float), strict=True))
        selector._query_embedding_attempted = set(queries)
        pools = {step["step_id"]: list(selector._build_soft_candidate_pool(step["capability"], step["category_hints"]))
                 for step in steps}
        write_json(output / "retrieval.json", retrieval_diagnostics(selector, pools, steps, "capability"))
        report["stage"] = "selection"
        selection = run_arm(selector, model, pools, goal, schema, context, output,
                            steps=steps, runtime_artifacts={"contract.table": table},
                            statistics=True, statistical_assessment=True, selection_only=True)
        if selection["status"] != "selected":
            raise ValueError(selection.get("error", "Selection failed"))
        answer = selection["prediction"]
        report.update(status="success", stage="selected",
                      operator=selection["steps"][0]["operator"])
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    report["elapsed_seconds"] = time.perf_counter() - started
    report["usage"] = model.usage_snapshot()
    write_json(output / "prediction.json", answer)
    run["report"] = report
    write_json(output / "run.json", report)
    # Reference labels are read only for offline scoring.
    spec = next(item for item in benchmark.load_eval_specs(args.split) if item.task_id == task.task_id)
    result = ResultSpec("statqa", task.task_id, METHOD, report["status"], answer=answer,
                        error=report.get("error"), usage=report["usage"])
    score = benchmark.evaluate([result], [spec])
    write_json(output / "evaluation.json", score)
    write_json(output / "reference.json", {"task_id": task.task_id, "gold": json.loads(spec.gold)})
    print(json.dumps({"run": report, "prediction": answer, "evaluation": score},
                     ensure_ascii=False, default=str), flush=True)
    return 0 if report["status"] == "success" else 1


if __name__ == "__main__":
    raise SystemExit(main())
