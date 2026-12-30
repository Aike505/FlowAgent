"""Freeze public task IDs for a 1 / 50 / full evaluation. No predictions or evaluators."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

SPLITS = {"parrot": ("dev", "test", 1393), "infiagent": ("dev", "dev", 257),
          "statqa": ("mini", "mini", 1163)}
QUOTAS = {"easy": 16, "medium": 25, "hard": 9}
SEED = "flowagent-stages-v1"


def ordered(ids):
    return sorted(ids, key=lambda task: (sha256(f"{SEED}/{task}".encode()).digest(), task))


def stages(name, pilot, full):
    """pilot is an ID → public difficulty mapping. Never infer difficulty from scores."""
    small_split, full_split, size = SPLITS[name]
    if len(full) != size or len(set(full)) != size:
        raise ValueError(f"Expected {size} distinct full-split IDs")
    if small_split == full_split and set(pilot) != set(full):
        raise ValueError("Mismatched source IDs for a shared split")
    if small_split != full_split and set(pilot).intersection(full):
        raise ValueError("Development and final IDs overlap")
    if name == "parrot":
        groups = {level: ordered(t for t, d in pilot.items() if d == level)[:n]
                  for level, n in QUOTAS.items()}
        if any(len(groups[k]) != n for k, n in QUOTAS.items()):
            raise ValueError("Not enough public tasks per difficulty for the planned pilot")
        first = groups["medium"][0]
        subset = ordered(t for group in groups.values() for t in group)
    else:
        first = "infiagent-179" if name == "infiagent" else ordered(pilot)[0]
        if first not in pilot:
            raise ValueError("Missing smoke-test ID")
        subset = ordered(t for t in pilot if t != first)[:49]
    subset = [first] + [t for t in subset if t != first]
    return {"benchmark": name, "version": SEED, "pilot_split": small_split, "full_split": full_split,
            "one": [first], "fifty": subset, "full": sorted(full),
            "pilot_difficulty": dict(Counter(pilot[i] for i in subset)) if name == "parrot" else {},
            "full_minus_pilot": sorted(set(full).difference(subset)) if small_split == full_split else None}


def main():
    from experiments.benchmarks.load_datasets import create_benchmark
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", choices=SPLITS)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    a, b, _ = SPLITS[args.benchmark]
    adapter = create_benchmark(args.benchmark, {"data_root": str(args.data_root.resolve())})
    tasks = adapter.load_tasks(a)
    pilot = {t.task_id: str(t.metadata.get("difficulty", "")).lower() for t in tasks}
    if len(tasks) != len(pilot):
        parser.error("Duplicate pilot ID")
    full = list(pilot) if a == b else [t.task_id for t in adapter.load_tasks(b)]
    manifest = stages(args.benchmark, pilot, full)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf8") as out:
        json.dump(manifest, out, indent=2, sort_keys=True)
        out.write("\n")
    print(sha256(args.output.read_bytes()).hexdigest(), args.output)


if __name__ == "__main__":
    main()
