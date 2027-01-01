"""Recompute percentages from frozen per-task decisions without any provider."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "results"
SIZES = {'parrot': (1393, 7), 'dabench': (257, 9), 'statqa': (1163, 6)}

def summarize(name, rows):
    size, variants = SIZES[name]
    groups = {}
    for row in rows:
        group = groups.setdefault(row["method"], {})
        task = row["task"]
        if not task or task in group:
            raise ValueError(f"{name}: missing or duplicate task {task}")
        values = {k: int(v) for k, v in row.items() if k not in ("task", "method")}
        if name == "dabench":
            if values["whole"] not in (0, 1) or not 0 <= values["correct"] <= values["total"] or values["total"] < 1:
                raise ValueError("Invalid DABench decision")
        elif not set(values.values()) <= {0, 1}:
            raise ValueError("Expected binary outcomes")
        group[task] = values
    if len(groups) != variants or len({frozenset(g) for g in groups.values()}) != 1:
        raise ValueError(f"{name}: unmatched cohorts")
    result = {}
    for method, cases in groups.items():
        if len(cases) != size:
            raise ValueError(f"{name}: expected {size} tasks")
        def total(field):
            return sum(r[field] for r in cases.values())
        if name == "dabench":
            if total("total") != 456:
                raise ValueError("Expected 456 subquestions")
            values = {"ABQ": total("whole") / size,
                      "PASQ": sum(r["correct"] / r["total"] for r in cases.values()) / size,
                      "UASQ": total("correct") / total("total")}
        else:
            values = {k: total(k) / size for k in next(iter(cases.values()))}
        result[method] = {key: round(value * 100, 2) for key, value in values.items()}
    return result


def replay(name):
    file = ROOT / "tables" / (name + ".csv")
    hashes = json.loads((ROOT / "checksums.json").read_text())
    if hashlib.sha256(file.read_bytes()).hexdigest() != hashes[file.name]:
        raise ValueError(f"Checksum mismatch: {file.name}")
    with file.open(encoding="utf8", newline="") as f:
        return summarize(name, csv.DictReader(f))


def render(names):
    sections = []
    for name in names:
        data = replay(name)
        fields = list(next(iter(data.values())))
        lines = [f"## {name} ({SIZES[name][0]} tasks, %)", "",
                 "Method | " + " | ".join(fields), " | ".join(["---"] * (1 + len(fields)))]
        for method, values in data.items():
            lines.append(method + " | " + " | ".join(f"{values[k]:.2f}" for k in fields))
        sections.append("\n".join(lines))
    return "\n\n".join(sections) + "\n"


def checked_rows(name):
    path = ROOT / "tables" / name
    hashes = json.loads((ROOT / "checksums.json").read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != hashes[name]:
        raise ValueError(f"Checksum mismatch: {name}")
    return list(csv.DictReader(path.open(encoding="utf8", newline="")))


def resource_tables():
    print("## Table 1. Mean recorded tokens per PARROT request")
    for row in checked_rows("tokens.csv"):
        if int(row["tasks"]) != 1393:
            raise ValueError("Invalid PARROT denominator")
        print(row["method"], round(int(row["tokens"]) / 1393))
    ids = {r["task"] for r in checked_rows("dabench.csv")}
    groups = {}
    for row in checked_rows("execution.csv"):
        group = groups.setdefault(row["method"], {})
        counts = int(row["early"]), int(row["final"])
        if row["task"] in group or min(counts) < 0:
            raise ValueError("Duplicate task or negative count")
        group[row["task"]] = counts
    if len(groups) != 4 or any(set(g) != ids for g in groups.values()):
        raise ValueError("Mismatched execution cohorts")
    print("\n## Table 5. Questions with early calls, early calls, final calls")
    for method, rows in groups.items():
        early, final = zip(*rows.values())
        print(method, sum(x > 0 for x in early), sum(early), sum(final))


if __name__ == "__main__":
    print(render(SIZES))
    resource_tables()
