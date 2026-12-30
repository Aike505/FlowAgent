"""Public requirement counts and actual committed runtime counts stay separate."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re

from experiments.runners.operator_freeze import ROOT, snapshot
from experiments.benchmarks.load_datasets import InfiAgentBenchmark

PATTERNS = {
    "descriptive_stats": r"\b(mean|median|standard deviation|variance|summary statistics|average)\b",
    "correlation_matrix": r"\bcorrelation\b",
    "hypothesis_test": r"\b(shapiro|kolmogorov|anderson|p-value|hypothesis|significance|normal distribution)\b",
    "simple_regression": r"\b(regression|predict|prediction|machine learning|model)\b",
    "cast_column_types": r"\b(convert.{0,35}(?:type|int|float)|data type|numeric|numerical)\b",
    "normalize_numeric_columns": r"\b(normaliz|standardiz|min.max|scal)[a-z]*\b",
    "groupby_aggregate": r"\b(for each|per.{0,20}separately|each.{0,25}(?:group|class|country)|group by)\b",
    "drop_missing_rows": r"\b(missing|null|listwise deletion|complete.{0,10}(?:rows|cases))\b",
    "fill_missing_values": r"\b(imput|fill|replac).{0,25}(?:missing|null)\b",
    "detect_outliers_zscore": r"\b(z.score|outlier)\b",
    "filter_outliers_iqr": r"\b(iqr|interquartile)\b",
    "derive_numeric_column": r"\b(new feature|new column|difference|sum.{0,15}columns|transform)\b",
    "sort_by": r"\b(highest|lowest|largest|smallest|sort|rank)\b",
    "count_rows": r"\b(number of|how many|count|total.{0,15}outliers)\b",
    "round_numeric_values": r"\b(round|decimal)[a-z]*\b",
    "distribution_moments": r"\b(skewness|kurtosis)\b",
}


def audit(tasks_path: Path | None, output: Path, runtime_roots: list[Path]):
    if tasks_path is None:
        benchmark = InfiAgentBenchmark()
        tasks = [{"id": task.task_id, "instruction": task.instruction,
                  "concepts": task.metadata["concepts"]} for task in benchmark.load_tasks("dev")]
        tasks_path = benchmark.run_data_path
    else:
        tasks = [json.loads(line) for line in tasks_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if any("gold" in task or "common_answers" in task for task in tasks):
        raise ValueError("Audit input must be public TaskSpecs, never evaluator labels")
    observed = Counter()
    trace_count = 0
    seen = set()
    for root in runtime_roots:
        for path in root.rglob("*.runtime.json"):
            resolved = path.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            data = json.loads(path.read_text(encoding="utf-8"))
            execution = data.get("execution_trace") or data.get("hierarchical_execution") or data
            nodes = execution.get("node_trace", []) if isinstance(execution, dict) else []
            if nodes:
                trace_count += 1
            for node in nodes:
                if node.get("status") == "committed":
                    observed[str(node.get("operator"))] += 1
    texts = [str(task.get("instruction", "")) for task in tasks]
    frozen = snapshot()
    rows = []
    for name in frozen["operators"]:
        pattern = PATTERNS.get(name)
        # Unsupported lexical counts are null, never misleading zero-frequency claims.
        matches = sum(bool(re.search(pattern, text, re.I)) for text in texts) if pattern else None
        rows.append({"operator": name, "public_requirement_matches": matches,
                     "matching_rule": pattern, "observed_committed_calls": observed[name] if trace_count else None})
    concepts = Counter(concept for task in tasks for concept in task.get("concepts", []))
    result = {"public_tasks_sha256": hashlib.sha256(tasks_path.read_bytes()).hexdigest(),
              "public_task_count": len(tasks), "pilot_ids": [task["id"] for task in tasks[:30]],
              "concept_counts": dict(concepts), "actual_runtime_trace_count": trace_count,
              "scope": "public lexical demand is a proxy, NOT actual usage or benchmark accuracy",
              "opset_version": frozen["version"], "operators": rows}
    output.mkdir(parents=True, exist_ok=True)
    (output / "public_operator_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (output / "operator_demand.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader(); writer.writerows(rows)
    (output / "pilot_ids.json").write_text(json.dumps(result["pilot_ids"], indent=2) + "\n", encoding="utf-8")
    print(f"Audited {len(tasks)} public tasks, {len(rows)} operators, {trace_count} runtime traces")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "results/summaries/operator60_20261024")
    parser.add_argument("--runtime-root", type=Path, action="append", default=[])
    args = parser.parse_args()
    audit(args.tasks, args.output, args.runtime_root)


if __name__ == "__main__":
    main()
