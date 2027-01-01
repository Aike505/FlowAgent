"""Count observable events and compare paired bindings without exporting task content."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re


def complete_tags(answer, names):
    """Exactly one nonempty value per expected label. Whitespace between tags is optional."""
    if not isinstance(answer, str) or not names:
        return False
    token = re.compile(r"@([A-Za-z_]\w*)\[([^\]\n]+)\]")
    pairs = token.findall(answer)
    return (not token.sub("", answer).strip()
            and Counter(k for k, _ in pairs) == Counter(names)
            and all(v.strip() for _, v in pairs))


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def cases(root):
    if (root / "selection.json").exists():
        for case in read(root / "selection.json")["cases"]:
            yield f"infiagent-{case['id']}", root / "cases" / str(case["id"])
    else:
        for tid in read(root / "protocol.json")["ids"]:
            record = read(root / tid / "record.json")
            if record["task_id"] != tid:
                raise ValueError("record mismatch")
            yield tid, root / tid / record["attempt"]


def measure(root):
    counts = Counter()
    paths = {}
    flags = set()
    for tid, folder in cases(root):
        if tid in paths:
            raise ValueError("duplicate id")
        paths[tid] = {}
        counts["tasks"] += 1
        if (folder / "manifest.json").exists():
            events = read(folder / "manifest.json")["executions"]
            counts["manifests"] += 1
            counts["operator_attempts"] += len(events)
            counts["early_executions"] += sum(e["phase"] == "early" for e in events)
        if not (folder / "review.json").exists():
            continue
        sem = read(folder / "review.json").get("semantics", {})
        if not sem:
            continue
        flags.add((sem.get("backward"), sem.get("contracts"), sem.get("policy")))
        counts["reviews"] += 1
        # Final executions can postdate review.json. Prefer finalized observer events.
        events = (read(folder/"observations.json") if (folder/"observations.json").exists()
                  else sem.get("observations", []))
        counts["prediction_conflicts"] += sum(len(e.get("conflicts",{})) for e in events)
        obs = [o for o in sem.get("observations", []) if o["purpose"] != "result"]
        counts["observations"] += len(obs)
        counts["observed_tasks"] += bool(obs)
        for step, s in sem.get("steps", {}).items():
            counts["steps"] += 1
            counts["reranked"] += int(bool(s.get("order_changed")))
            counts["backward_hits"] += int(any(s.get(k) for k in ("consumers","plan","output_requirement")))
            counts["binding_exclusions"] += s.get("infeasible_bindings",0)
            counts["excluded"] += len(s.get("excluded") or {})
            counts["conflicts"] += (s.get("decision") or {}).get("status") == "conflict"
            if s.get("operator") and s.get("pool"):
                counts["selected_with_pool"] += 1
                counts["selected_in_pool"] += s["operator"] in s["pool"]
            paths[tid][step] = {k:s.get(k) for k in
                                ("pool","candidates","operator","inputs","parameters")}
    return dict(counts=counts, flags=sorted(flags, key=str)), paths


def paired(base, other):
    if base.keys() != other.keys():
        raise ValueError("different cohorts")
    totals = Counter()
    for tid, a in base.items():
        b = other[tid]
        totals["unmatched_steps"] += len(a.keys() ^ b.keys())
        for step in a.keys() & b.keys():
            left, right = a[step], b[step]
            if not left["operator"] or not right["operator"]:
                totals["incomplete"] += 1
                continue
            totals["aligned"] += 1
            for key in left:
                totals[key + "_changed"] += left[key] != right[key]
            if left["pool"] and left["pool"] == right["pool"]:
                totals["same_pool"] += 1
                totals["same_pool_changed_binding"] += any(
                    left[k] != right[k] for k in ("operator","inputs","parameters"))
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    base = None
    for root in args.runs:
        metrics, traces = measure(root)
        if base is None:
            base = traces
        else:
            metrics["vs_first"] = paired(base, traces)
        print(json.dumps({"name":root.name, **metrics}))
