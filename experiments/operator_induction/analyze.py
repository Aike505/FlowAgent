"""Recompute the pilot tables from immutable predictions, scores and usage."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime
import json
from pathlib import Path
import re

from experiments.baselines.table_craft.common import digest, write_json

ROOT = Path(__file__).resolve().parents[2]


def load_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def failure_kind(detail, score):
    if score.get("task_normalized_correct"):
        return "answer_equivalent_correct"
    error = str(detail.get("error") or "")
    if detail.get("answer"):
        return "delivered_but_answer_incorrect"
    if detail.get("execution_success"):
        return "answer_binding_or_delivery_failure"
    lower = error.lower()
    if any(x in lower for x in ("outside retrieved", "unsupported", "missing capability")):
        return "coverage_or_selection_failure"
    if any(x in lower for x in ("column", "cannot insert", "not in index", "not found", "keyerror")):
        return "schema_or_parameter_failure"
    if any(x in lower for x in ("dtype", "operand", "convert", "numeric", "mean")):
        return "value_type_or_numeric_failure"
    return "other_execution_or_plan_failure"


def analyze_run(run):
    from experiments.runners.store import RunStore
    RunStore(run).verify_completed()
    audit = json.loads((run / "evaluation_audit.json").read_text(encoding="utf-8"))
    assert digest(run / "predictions.jsonl") == audit["predictions_sha256"]
    scores = {s["task_id"]: s for s in audit["answer_scores"]}
    stage = load_rows(run / "task_metrics.csv")
    snapshot = json.loads((run / "source_snapshot.json").read_text(encoding="utf-8"))
    library = ROOT / snapshot["config"]["library"]
    import yaml
    from flowagent.library.library_loader_local import _build_card
    from flowagent.core.execution.validator import DSLValidator
    registry = yaml.safe_load((library / "library/registry.yaml").read_text(encoding="utf-8"))
    cards = {n: {"card": _build_card(n, c)} for n, c in registry["operators"].items()}
    validator = DSLValidator(cards)
    usage = load_rows(run / "usage.csv")
    cases = []
    for row in stage:
        detail_path = run / "details" / (row["task_id"] + ".json")
        detail = json.loads(detail_path.read_text(encoding="utf-8"))
        score = scores[row["task_id"]]
        valid, static_error = False, None
        dsl_path = run / "details" / (row["task_id"] + ".flowdsl")
        if dsl_path.exists():
            try:
                ast = validator.parser.parse(dsl_path.read_text(encoding="utf-8"))
                validator.validate_ast(ast, auto_fix=False)
                valid = True
            except Exception as exc:
                static_error = str(exc)
        cases.append({"task_id": row["task_id"], "dsl_generated": row["dsl_generated"] == "pass",
            "dsl_static_valid": valid, "static_error": static_error,
            "execution_success": row["execution"] == "pass", "answer_delivered": bool(detail.get("answer")),
            "strict_correct": bool(score["task_strict_correct"]),
            "equivalent_correct": bool(score["task_normalized_correct"]),
            "correct_subanswers": score["correct_sub_questions"], "total_subanswers": score["total_sub_questions"],
            "failure_class": failure_kind(detail, score), "error": detail.get("error"),
            "selected_operators": detail.get("retrieval", {}).get("selected", []),
            "detail": detail_path.relative_to(ROOT).as_posix()})
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    totals = {key: sum(int(c[key]) for c in cases) for key in (
        "dsl_generated", "dsl_static_valid", "execution_success", "answer_delivered", "strict_correct", "equivalent_correct",
        "correct_subanswers", "total_subanswers")}
    totals["tasks"] = len(cases)
    costs = {key: sum(float(r.get(key) or 0) for r in usage) for key in (
        "llm_calls", "input_tokens", "output_tokens", "total_tokens", "embedding_calls", "embedding_items")}
    elapsed = (datetime.fromisoformat(summary["completed_at"].replace("Z", "+00:00")) -
               datetime.fromisoformat(summary["created_at"].replace("Z", "+00:00"))).total_seconds()
    drift = []
    for relative, sha in snapshot["files"].items():
        expected = sha["sha256"] if isinstance(sha, dict) else sha
        copy = run / "source_snapshot" / relative
        if digest(copy) != expected:
            drift.append("snapshot_copy:" + relative)
        if digest(ROOT / relative) != expected:
            drift.append("current_workspace:" + relative)
    log = (run / (run.name + ".log")).read_text(encoding="utf-8")
    start_event = next(line for line in log.splitlines() if '"stage": "run_started"' in line)
    parallel = int(re.search(r'"parallel":\s*(\d+)', start_event)[1])
    return {"run_id": run.name, "totals": totals, "usage": costs, "wall_seconds": elapsed,
            "parallel": parallel, "analysis_script_sha256": digest(Path(__file__)),
            "failure_classes": dict(Counter(c["failure_class"] for c in cases)), "cases": cases,
            "source_snapshot_timing": snapshot.get("timing"), "source_drift_against_current": drift,
            "hashes": {name: digest(run / name) for name in (
                "predictions.jsonl", "evaluation_audit.json", "task_metrics.csv", "usage.csv", "source_snapshot.json")}}


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--paper-evidence", type=Path)
    args = parser.parse_args()
    run = ROOT / "results/runs" / args.run_id
    result = analyze_run(run)
    frozen = json.loads((args.library / "freeze.json").read_text(encoding="utf-8"))
    # Early schema-4 exploration freezes omitted descriptive groups/table lists.
    # Recover these from saved source metadata, never private target labels.
    if 'capability_groups' not in frozen:
        import yaml
        frozen['capability_groups']=yaml.safe_load((args.library/'library/registry.yaml').read_text('utf8'))['capability_groups']
    if 'tables' not in frozen:
        sources=[]
        for name in ['source_qa_original.json','new_source_qa.json']:
            path=args.library.parent/name
            if path.exists():sources.extend(json.loads(path.read_text('utf8')))
        if not sources:raise ValueError('Freeze has no table/source metadata for boundary analysis')
        frozen['tables']=[dict(sha256=s['sha256'],source_sha256=s.get('source_sha256',s['sha256'])) for s in sources]
    for relative, sha in frozen["files"].items():
        assert digest(args.library / relative) == sha
    records = [json.loads(p.read_text(encoding="utf-8")) for p in args.library.glob("candidates/*/record.json")]
    result["library"] = {"freeze_id": frozen["freeze_id"], "candidate_count": frozen["candidate_count"],
        "operator_count": frozen["operator_count"], "groups": {
            k: len(v["supported_operators"]) for k, v in frozen["capability_groups"].items()},
        "inherited_construction_usage": frozen["usage"],
        "incremental_metadata_repack_usage": frozen.get("incremental_usage", {}),
        "candidate_failures": [{"candidate_id": r["candidate_id"], "error": r.get("error")}
                               for r in records if r["status"] != "validated"]}
    # Public task inputs only; the scorer's private labels stay outside this check.
    from experiments.benchmarks.load_datasets import InfiAgentBenchmark
    ids = {c["task_id"] for c in result["cases"]}
    tasks = [t for t in InfiAgentBenchmark().load_tasks("dev") if t.task_id in ids]
    target_hashes = {i.sha256 for t in tasks for i in t.inputs}
    source_hashes = {s[k] for s in frozen["tables"] for k in ("sha256", "source_sha256")}
    result["data_boundary"] = {"selected_source_tables": len(frozen["tables"]),
        "selected_target_table_hashes": len(target_hashes),
        "exact_byte_overlap": sorted(source_hashes & target_hashes),
        "interpretation": "byte_nonidentity_only_not_proof_of_semantic_disjointness"}
    write_json(args.output / "pilot_analysis.json", result)
    t = result["totals"]
    lines = [f"# Table-only CRAFT-inspired DSL pilot: {args.run_id}", "",
        "This is a cross-dataset construction and execution pilot, not a matched superiority experiment.", "",
        "| Stage | Count | Fixed denominator |", "|---|---:|---:|",
        *[f"| {key} | {t[key]} | {t['tasks']} |" for key in (
            "dsl_generated", "dsl_static_valid", "execution_success", "answer_delivered", "strict_correct", "equivalent_correct")],
        "", "## Failure classes", "", *[f"- {k}: {v}" for k, v in result["failure_classes"].items()],
        "", "## Case evidence", "", "| Task | DSL | Execution | Delivered | Strict | Equivalent | Failure class |",
        "|---|---|---|---|---|---|---|",
        *[f"| {c['task_id']} | {c['dsl_generated']} | {c['execution_success']} | {c['answer_delivered']} | {c['strict_correct']} | {c['equivalent_correct']} | {c['failure_class']} |" for c in result["cases"]],
        "", "Full hashes, errors, usage, source checks and source/target overlap checks: pilot_analysis.json."]
    (args.output / "pilot_analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if args.paper_evidence:
        commands = {"PilotTasks": t["tasks"], "PilotGenerated": t["dsl_generated"],
                    "PilotStaticValid": t["dsl_static_valid"],
                    "PilotExecuted": t["execution_success"], "PilotDelivered": t["answer_delivered"],
                    "PilotStrict": t["strict_correct"], "PilotEquivalent": t["equivalent_correct"],
                    "PilotOperators": frozen["operator_count"], "PilotCandidates": frozen["candidate_count"],
                    "PilotConstructionCalls": frozen["usage"]["llm_calls"],
                    "PilotOnlineCalls": int(result["usage"]["llm_calls"]),
                    "PilotOnlineTokens": int(result["usage"]["total_tokens"])}
        args.paper_evidence.mkdir(parents=True, exist_ok=True)
        (args.paper_evidence / "pilot_numbers.tex").write_text(
            "% Generated by experiments.operator_induction.analyze; see pilot_analysis.json.\n" +
            "\n".join("\\newcommand{\\" + k + "}{" + str(v) + "}" for k, v in commands.items()) + "\n",
            encoding="utf-8")
        write_json(args.paper_evidence / "pilot_analysis.json", result)
    print(json.dumps({"totals": t, "usage": result["usage"],
                      "source_drift": result["source_drift_against_current"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
