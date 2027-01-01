"""Summarize completed, matched DABench runs without exposing prompts or answers."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def classify(row, score, valid, events=()):
    error = row.get("error", "").lower()
    if any(t in error for t in ("connection error", "timed out", "error code: 5", "error code: 429")):
        return "Infrastructure Failure"
    if not valid:
        if events and events[-1].get("status") == "failed" and events[-1].get("phase") == "early":
            return "Observation Failure"
        return {"planning": "Planning Failure", "retrieval": "Retrieval Failure",
                "selection": "Binding Failure", "semantic_binding": "Semantic Conflict" if "semanticconflict" in error else "Binding Failure",
                "compilation": "DSL Generation Failure", "static_validation": "DSL Generation Failure",
                "execution": "Execution Failure", "materialization": "Execution Failure", "answer_extraction": "Answer Extraction Failure",
                "observation": "Observation Failure", "answered": "Output Format Failure"}.get(row["stage"], "Unresolved")
    if score["task_official_correct"]:
        return "correct"
    return "partial" if score["correct_sub_questions"] else "Unresolved"


def summarize(root, data=Path("data/raw")):
    config = read(root / "run_config.json")
    summary = read(root / "summary.json")
    cases = read(root / "selection.json")["cases"]
    scores = read(root / "official_evaluation.json")["task_metrics"]
    questions = data / "infiagent/repo/examples/DA-Agent/data/da-dev-questions.jsonl"
    if hashlib.sha256(questions.read_bytes()).hexdigest() != read(root / "selection.json")["questions_sha256"]:
        raise ValueError("Question version mismatch")
    formats = {q["id"]: q["format"] for q in map(json.loads, questions.read_text(encoding="utf8").splitlines())}
    totals = Counter()
    labels = {}
    for case, score in zip(cases, scores, strict=True):
        cid = case["id"]
        folder = root / "cases" / str(cid)
        row = read(folder / "prediction.json")
        assert row["task_id"] == score["task_id"] == f"infiagent-{cid}"
        tags = set(re.findall(r"@([A-Za-z_]\w*)\[", formats[cid]))
        lines = (row["answer"] or "").strip().splitlines()
        found = [re.fullmatch(r"@([A-Za-z_]\w*)\[([^\]\n]+)\]", line) for line in lines]
        valid = bool(tags and len(found) == len(tags) and {m[1] for m in found if m and m[2].strip()} == tags)
        totals["valid"] += int(valid)
        events = read(folder / "manifest.json")["executions"]
        labels[cid] = classify(row, score, valid, events)
        totals["operator_calls"] += len(events)
        totals["early"] += sum(e["phase"] != "final" for e in events)
        if (folder / "review.json").exists():
            review = read(folder / "review.json")
            totals["normalized"] += len(review.get("normalized_bindings", {}))
            for step in review.get("semantics", {}).get("steps", {}).values():
                totals["conflicts"] += int(step.get("decision", {}).get("status") == "conflict")
                totals["backward"] += int(bool(step.get("consumers") or step.get("plan") or step.get("output_requirement")))
    if len(labels) != summary["tasks"]:
        raise ValueError("Missing or duplicate predictions")
    return dict(version=root.name, config_hash=hashlib.sha256((root / "run_config.json").read_bytes()).hexdigest(),
                config=config, **summary, **totals, outcomes=labels, distribution=dict(Counter(labels.values())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    results = [summarize(r) for r in args.runs]
    base = results[0]
    for r in results:
        if r["outcomes"].keys() != base["outcomes"].keys():
            raise ValueError("Unpaired cohort")
        for field in ("model", "embedding_model", "temperature", "parallel", "official_data_commit", "max_retries"):
            if r["config"][field] != base["config"][field]:
                raise ValueError("Unpaired " + field)
        for key, value in (("gains", True), ("losses", False)):
            r[key] = [k for k, v in r["outcomes"].items() if (v == "correct") == value
                      and (base["outcomes"][k] == "correct") != value]
        print(r["version"], r["execution_success"], r["valid"], r["correct_tasks"],
              r["usage"]["total_tokens"], r["distribution"], "+", r["gains"], "-", r["losses"])
    if args.save:
        args.save.write_text(json.dumps(results, indent=2), encoding="utf8")
