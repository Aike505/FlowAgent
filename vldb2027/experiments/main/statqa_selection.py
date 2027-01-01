"""Evaluate the Direct-O-Stat selection stage on one public StatQA task."""

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
from dotenv import load_dotenv

from benchmarks.load_datasets import create_benchmark
from experiments.pilots.grammar_pilot import retrieval_diagnostics, run_arm, write_json
from experiments.runners.schemas import ResultSpec
from flowagent.core.operator_retrieval.operator_selector import OperatorSelector
from flowagent.core.table_summary import get_table_summary, planning_schema, serialize_table_summary
from flowagent.core.task_planning.category_planner import CategoryPlanner
from flowagent.library.library_loader_local import OPERATOR_ROOT_DIR, load_library
from flowagent.utils.llm_caller import ModelClient
from flowagent.utils.logger import TASK_ID
from flowagent.utils.model_evidence import EVIDENCE_DIR


ROOT = Path(__file__).resolve().parents[2]
METHOD = "direct-o-stat"


TASK_FAMILIES = {
    "correlation": "Correlation Analysis",
    "distribution_test": "Distribution Compliance Test",
    "contingency_table": "Contingency Table Test",
    "descriptive_statistics": "Descriptive Statistics",
    "variance_test": "Variance Test",
}


def selection_goal(metadata, statistical_task):
    family = TASK_FAMILIES[statistical_task]
    for line in metadata["method_classification"].splitlines():
        label, _, names = line.partition(":")
        if label.strip() == family:
            methods = [name.strip() for name in names.rstrip(" ;.").split(",") if name.strip()]
            if methods:
                break
    else:
        raise ValueError(f"Missing public StatQA method list for {family}")
    guidance = (
        ""
        + "\nOnly allowed names may appear in applicable_methods. Select only methods answering "
        "the requested statistical target. Choose at most one executable operator and ensure its "
        "parameters agree with your assessment. If none fits, use null for operator_name."
    )
    return (
        metadata["question"] + "\nPublic StatQA column metadata:\n"
        + json.dumps(metadata["column_metadata"], ensure_ascii=False)
        + "\nAllowed StatQA method names for " + family + ": " + json.dumps(methods)
        + "\nFor statistical_applicability.applicable_methods, copy exact names from this list. "
        "Evaluate each method against the question and its own StatQA prerequisites, including "
        "strict sample-size inequalities. Compare the relevant observed counts with each threshold "
        "and summarize decisive inclusions and exclusions in reason. Exclude methods with failed "
        "prerequisites. Keep uncertain conditions unknown. Consider all eligible methods even if "
        "the executable operator lacks them. Operator parameter codes belong only in suggested_params."
        + guidance
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("mini", "full"), default="mini")
    parser.add_argument("--task-id", default="statqa-mini-7")
    parser.add_argument("--data-root", type=Path, default=os.getenv("STATQA_DATA_ROOT", ROOT / "data/raw"))
    parser.add_argument("--env-file", type=Path, default=os.getenv("STATQA_ENV_FILE", ROOT / ".env"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--no-observed-statistics", action="store_true")
    parser.add_argument("--no-statistical-knowledge", action="store_true")
    parser.add_argument("--catalog", choices=["S0","S1","S2","S1P"],default="S2")
    parser.add_argument("--defer-score",action="store_true")
    args = parser.parse_args(argv)
    method = METHOD + "-no-prefilter"
    output = args.output.resolve()
    if args.no_observed_statistics:
        method += "-no-observed-statistics"
    if args.no_statistical_knowledge:
        method += "-no-statistical-knowledge"
    load_dotenv(args.env_file, override=True)
    output.mkdir(parents=True, exist_ok=False)
    EVIDENCE_DIR.set(output)
    TASK_ID.set(args.task_id)
    benchmark = create_benchmark("statqa", {"data_root": str(args.data_root), "run_dir": str(output)})
    # Read only public task data until the prediction has been saved.
    try:
        tasks = benchmark.load_tasks(args.split)
    except FileNotFoundError as exc:
        parser.error(f"Missing StatQA input {exc.filename}. Set --data-root or STATQA_DATA_ROOT "
                     "to the benchmark data directory containing statqa/repo.")
    task = next((item for item in tasks if item.task_id == args.task_id), None)
    if task is None:
        parser.error(f"Unknown task {args.task_id} in StatQA {args.split}")
    from flowagent.core.flow_config import resolve
    from flowagent.core.table_profile import TableProfile, read_frame
    arm = ("K" if not args.no_statistical_knowledge else "")+("S" if not args.no_observed_statistics else "")
    config = resolve("statqa",arm or "direct")
    table = read_frame(task.inputs[0].uri)
    profile = TableProfile.build(table,"table")
    summary = profile.summary
    schema = {"table": profile.planning()}
    context = profile.prompt()
    from hashlib import sha256
    from experiments.main.statqa_catalog import catalog, select
    if args.catalog=="S0":
        registry=OPERATOR_ROOT_DIR/"default"/"registry.yaml"
        _, _, operators=load_library(registry)
        cards={name: {"card": entry["card"]} for name,entry in operators.items()}
        digest=sha256(registry.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
    else:
        registry=OPERATOR_ROOT_DIR/"statqa"/"registry.yaml"
        cards,digest=catalog(registry,task.metadata["method_classification"])
    config.update(catalog=args.catalog,registry_sha256=digest,method_count=len(cards))
    if args.catalog!="S2":
        config["retrieval"]=dict(top_k=8)
    model = ModelClient(max_retries=0)
    goal = (task.metadata["question"] + "\nPublic StatQA column metadata:\n"
            + json.dumps(task.metadata["column_metadata"], ensure_ascii=False)
            + "\nThis is a statistical method selection task, not a calculation. "
            "Plan exactly one statistical capability step on the input table, identifying the "
            "task family and relevant columns (including control or strata if specified). "
            "Use only existing table column headers in required_fields. Preserve trailing spaces. "
            "Prefer an existing total column over constructing one. Metadata keys are not columns. "
            "Plan method selection even when the question mentions plotting or calculation. "
            "Classify by the statistical objective before consulting executable operator cards. "
            "For one summary statistic use descriptive_statistics and return statistical_target "
            "as mean, median, mode, range, quartile, standard_deviation, skewness or kurtosis. "
            "Skew and tail shape are descriptive. Comparing spread, ranges or variability between "
            "two variables is variance_test. Goodness of fit or comparing two distributions is "
            "distribution_test with statistical_target normality, uniform, gamma, exponential or "
            "two_sample. Association between categorical variables is contingency_table even if "
            "called correlation. Association between quantitative variables is correlation. "
            "Place a control or stratum last and explicitly set statistical_group for strata. "
            "Do not plan target tests, answer generation, or separate steps for alternative methods.")
    if args.catalog in ("S1","S2"):
        goal=goal.split("Classify by the statistical objective")[0]+(
            "Use the public method families to infer statistical_task from the question. "
            "Do not choose a particular method yet.")
    report = {"task_id": task.task_id, "method": "flowagent", "historical_method": method,
              "effective":config, "profiling":profile.metrics, "evaluation_scope": "selection_only",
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
        family=TASK_FAMILIES[steps[0]["statistical_task"]]
        if args.catalog!="S0":
            steps[0]["category_hints"]=[family]
            steps[0]["category"]=family
        if args.catalog=="S2":
            pools={steps[0]["step_id"]:list(cards)}
            write_json(output/"retrieval.json",{"candidates":pools})
        else:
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
        report["stage"]="selection"
        available=pools[steps[0]["step_id"]]
        report.update(predicted_family=family,candidate_pool=available)
        if args.catalog=="S1P":
            # Restore historical public family scope, using only the predicted task.
            available=[n for n in available if cards[n]["card"]["category"]==family]
            if not available or set(available)!={n for n,v in cards.items() if v["card"]["category"]==family}:
                raise ValueError("Incomplete predicted family")
            report["allowed_methods"]=available
        if args.catalog!="S0":
            answer,seconds,trace=select(model,task,steps[0],schema,table,available,
                knowledge=not args.no_statistical_knowledge,observed=not args.no_observed_statistics,
                family=family if args.catalog=="S1P" else None)
            report["profiling"].update(extended_statistics=not args.no_observed_statistics,statistics_time=seconds)
            report.update(status="success",stage="selected",selection_trace=trace)
        else:
            selection_prompt = selection_goal(task.metadata, steps[0]["statistical_task"])
            selection = run_arm(selector, model, pools, selection_prompt,
                                schema, context, output,
                                steps=steps, runtime_artifacts={"contract.table": table},
                                statistics=True, statistical_assessment=True, selection_only=True,
                                observed_statistics=not args.no_observed_statistics,
                                statistical_knowledge=not args.no_statistical_knowledge)
            report["profiling"].update(extended_statistics=not args.no_observed_statistics,
                                       statistics_time=selection.get("statistics_time",0.0))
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
    write_json(output / "run.json", report)
    if args.defer_score:
        return int(report["status"]!="success")
    # Reference labels are read only for offline scoring.
    spec = next(item for item in benchmark.load_eval_specs(args.split) if item.task_id == task.task_id)
    result = ResultSpec("statqa", task.task_id, method, report["status"], answer=answer,
                        error=report.get("error"), usage=report["usage"])
    score = benchmark.evaluate([result], [spec])
    write_json(output / "evaluation.json", score)
    write_json(output / "reference.json", {"task_id": task.task_id, "gold": json.loads(spec.gold)})
    print(json.dumps({"run": report, "prediction": answer, "evaluation": score},
                     ensure_ascii=False, default=str), flush=True)
    return 0 if report["status"] == "success" else 1


if __name__ == "__main__":
    raise SystemExit(main())
