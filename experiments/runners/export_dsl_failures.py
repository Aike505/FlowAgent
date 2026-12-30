"""Export compact, non-Gold evidence for DSL failures in a frozen run."""
from __future__ import annotations
import argparse
import csv
import json
import re
from pathlib import Path
from experiments.runners.dsl_failure_diagnostics import classify_failure, checkpoint_summary
from experiments.runners.store import PROJECT_ROOT


def export_failures(run_dir: Path) -> dict:
    with (run_dir / "task_metrics.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    failures = []
    for row in rows:
        if row.get("dsl_generated") != "fail":
            continue
        task_id = row["task_id"]
        path = run_dir / "details" / (re.sub(r"[^A-Za-z0-9_.-]", "_", task_id) + ".json")
        try:
            detail = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        except (ValueError, OSError):
            detail = {}
        planning = detail.get("planning") if isinstance(detail, dict) else {}
        planning = planning if isinstance(planning, dict) else {}
        failure = planning.get("failure")
        failure = failure if isinstance(failure, dict) else {}
        failures.append({
            "task_id": task_id,
            "dsl_generated": row.get("dsl_generated"),
            **classify_failure(detail, row["dsl_generated"], row.get("dsl_executable") or ""),
            "planner_failure": {
                "subtask_id": str(failure.get("subtask_id") or "")[:80],
                "validation": str(failure.get("validation") or "")[:800],
            },
            "checkpoints": checkpoint_summary(planning.get("checkpoints")),
            "detail_available": bool(detail),
        })
    return {"run_id": run_dir.name, "dsl_fail_count": len(failures),
            "source": "task_metrics.csv + compact details; no Gold",
            "warning": "Earlier runs may lack planner checkpoints, leaving root cause unknown.",
            "failures": failures}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--runs-root", type=Path, default=PROJECT_ROOT / "results" / "runs")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", args.run_id):
        parser.error("invalid run-id")
    run_dir = args.runs_root / args.run_id
    result = export_failures(run_dir)
    output = args.output or (run_dir / "dsl_failures_export.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Found {result['dsl_fail_count']} DSL failed tasks. Saved: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
