"""Paired protocol used by semantic_batch. No provider calls without --execute."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from uuid import uuid4

from flowagent.core.trace.run_record import digest, revision


def read(path):
    return path.read_text(encoding="utf-8-sig")


def load(path):
    return json.loads(read(path))


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf8")
    tmp.replace(path)


def cohort(config, data, limit, *, lock_targets=False):
    split = config["split"]
    if split not in ("dev", "test"):
        raise ValueError("Unknown split")
    if limit is not None and (type(limit) is not int or limit <= 0):
        raise ValueError("Expected a positive limit")
    source = data / "parrot" / split / "benchmark.jsonl"
    rows, targets = {}, {}
    for line in read(source).splitlines():
        row = json.loads(line)
        tid = f'parrot-{split}-{row["task_id"]}'
        if not re.fullmatch(r"[\w.-]+", tid) or tid in rows:
            raise ValueError("Invalid or duplicate task ID")
        rows[tid] = row["input_table"]
        if lock_targets:
            targets[tid] = row["target_table"]
    ids = config.get("tasks", sorted(rows))[:limit]
    if not ids or len(ids) != len(set(ids)) or not set(ids) <= rows.keys():
        raise ValueError("Invalid task selection")
    inputs = source.parent / "inputs"
    names = sorted({name for tid in ids for name in rows[tid]})
    if any(Path(n).name != n for n in names):
        raise ValueError("Invalid table path")
    hashes = {"questions": digest(source), "tables": {n: digest(inputs / n) for n in names}}
    if lock_targets:
        if any(Path(targets[t]).name != targets[t] for t in ids):
            raise ValueError("Invalid target path")
        hashes["targets"] = {t: digest(source.parent / "targets" / targets[t]) for t in ids}
    return ids, hashes


def launch(dest, args, env):
    command = [sys.executable, "-m", "experiments.runners.pilots.parrot_direct_o",
               "--output", str(dest), *args]
    with dest.with_suffix(".log").open("x", encoding="utf8") as log:
        subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)


def complete(dest):
    marker = dest / "complete.json"
    if not marker.exists():
        return False
    for filename, expected in load(marker).items():
        if digest(dest / filename) != expected:
            raise ValueError(f"Modified result: {dest / filename}")
    return True


def solve(dest, args, env, capture=None):
    if capture and "--paper-method" in args:
        raise ValueError("Independent methods cannot use capture")
    # A completed failure is a measured outcome. Only interrupted work is retried.
    marker = dest / "complete.json"
    if complete(dest):
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    for old in (dest, dest.with_suffix(".log")):
        if old.exists():
            old.rename(old.with_name(old.name + ".interrupted-" + uuid4().hex))
    env = dict(env, PYTHONUTF8="1")
    env.pop("FA_CAPTURE", None)
    if capture:
        env["FA_CAPTURE"] = str(capture.resolve())
    launch(dest, args, env)
    run = load(dest / "run.json")
    index = load(dest / "manifest.json")
    if run["model"] != env["LLM_MODEL"] or run["embedding_model"] != env["EMBEDDING_MODEL"]:
        raise ValueError("Model mismatch")
    if any(call["status"] != "completed" for call in index["calls"]):
        raise RuntimeError(f"Model infrastructure failure, see {dest}")
    if capture:
        if (index["inputs"] != load(capture / "manifest.json")["inputs"]
                or index["settings"]["observation_trigger"] != dest.name
                or index["settings"]["observation_budget"] != int(args[args.index("--observation-budget") + 1])):
            raise ValueError(f"Unpaired settings in {dest}")
        for name in ("planning.json", "retrieval.json"):
            if load(dest / name) != load(capture / name):
                raise ValueError(f"Unpaired {name}")
    files = ["run.json", "manifest.json", *index["files"]]
    if "--paper-method" in args:
        if capture or run.get("protocol") != "independent" or run["method"] != dest.name:
            raise ValueError("Unexpected protocol or method")
        if run["usage"]["llm_calls"] > run["call_budget"]:
            raise ValueError("Model call budget exceeded")
    if capture or "--paper-method" in args:
        files.append("evaluation.json")
    for item in index["calls"]:
        files.extend([item["request"], item["request"].replace(".request.json", ".response.json")])
    save(marker, {name: digest(dest / name) for name in files})


def cost_row(dest, run):
    index = load(dest / "manifest.json")
    counts = Counter(e["phase"] for e in index["executions"])
    missing = sum(not item["usage"] for item in index["calls"] if item["stage"] != "embedding")
    return dict(early=counts["early"], final=counts["final"], replay=counts["replay"],
                online=counts["early"] + counts["final"] + counts["execution"],
                unmetered_calls=missing, seconds=index["wall_seconds"], **run["usage"])


def summarize(root, spec):
    rows, shared = [], []
    for task in spec["ids"]:
        base = root / task
        capture = base / "capture"
        if not complete(capture):
            continue
        source = load(capture / "run.json")
        shared.append(dict(task=task, status=source["status"], usage=source["usage"],
                           seconds=load(capture / "manifest.json")["wall_seconds"]))
        for alias in spec["models"]:
            for trigger in spec["config"]["strategies"]:
                dest = base / alias / trigger
                row = dict(task=task, model=alias, strategy=trigger)
                if source["status"] != "captured":
                    rows.append(dict(row, status="capture_failed", EA=0, PV=0))
                    continue
                if not complete(dest):
                    continue
                run, score = load(dest / "run.json"), load(dest / "evaluation.json")
                rows.append(dict(row, status=run["status"], EA=score["EA"], PV=score["PV"],
                                 pair=run.get("pair", {}).get("status"), **cost_row(dest, run)))
    groups = []
    baseline = {(r["task"], r["model"]): r["EA"] for r in rows if r["strategy"] == "decision"}
    for alias in spec["models"]:
        for trigger in spec["config"]["strategies"]:
            arm = [r for r in rows if r["model"] == alias and r["strategy"] == trigger]
            diff = [r["EA"] - baseline[r["task"], alias] for r in arm if (r["task"], alias) in baseline]
            totals = {k: sum(r.get(k, 0) for r in arm) for k in
                      ("EA", "PV", "early", "online", "replay", "llm_calls", "total_tokens", "unmetered_calls", "seconds")}
            groups.append(dict(model=alias, strategy=trigger, completed=len(arm), planned=len(spec["ids"]),
                               EA=totals["EA"] / len(arm) if arm else None,
                               PV=totals["PV"] / len(arm) if arm else None,
                               failures=sum(r["status"] != "success" for r in arm),
                               totals=totals, paired=len(diff), gains=diff.count(1), losses=diff.count(-1)))
    save(root / "summary.json", dict(shared=shared, groups=groups, rows=rows))
    return groups


def lock_protocol(root, spec):
    root.mkdir(parents=True, exist_ok=True)
    protocol = root / "protocol.json"
    if protocol.exists():
        if load(protocol) != spec:
            raise ValueError("Protocol changed; use a separate output directory")
    elif any(root.iterdir()):
        raise ValueError("Unidentified output directory")
    else:
        save(protocol, spec)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("experiments/benchmarks/data"))
    parser.add_argument("--knowledge", type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--summary-only", action="store_true")
    parser.add_argument("--scale", choices=["smoke", "stage", "full"])
    parser.add_argument("--models", nargs="+")
    args = parser.parse_args()
    root = args.output
    config = load(args.matrix)
    if config.get("protocol") == "independent":
        from .parrot_paper import main_matrix
        return main_matrix(args, config)
    if args.models or args.scale or config.get("protocol", "fixed") != "fixed":
        parser.error("Invalid fixed-plan protocol options")
    if args.summary_only:
        protocol = load(root / "protocol.json")
        if protocol["config"] != config:
            parser.error("Matrix and saved protocol differ")
        print(json.dumps(summarize(root, protocol)))
        return
    ids, inputs = cohort(config, args.data_root, config.get("limit"))
    arms = config["strategies"]
    if not arms or len(set(arms)) != len(arms) or set(arms) - {"schema", "decision", "needs", "contract"}:
        parser.error("Invalid strategies")
    if args.execute and "needs" in arms and not args.knowledge:
        parser.error("needs requires --knowledge shared by all strategies")
    if args.knowledge:
        from flowagent.core.semantics.contract_knowledge import load_knowledge
        from flowagent.library.library_loader_local import configured_registry
        load_knowledge(args.knowledge, configured_registry(Path("experiments/config.yaml")))
    models = config["models"]
    if not models or any(not re.fullmatch(r"[A-Za-z0-9_-]+", k) or k.lower() == "capture" for k in models):
        parser.error("Invalid model aliases")
    if config["planner"] not in models or type(config["budget"]) is not int or config["budget"] < 0:
        parser.error("Invalid planner or observation budget")
    if config.get("generation", "direct") not in ("direct", "bnf"):
        parser.error("Invalid generation mode")
    if len({a.casefold() for a in models}) != len(models):
        parser.error("Aliases must name distinct output directories")
    bindings = config.get("bindings", {})
    if set(bindings) - set(ids):
        parser.error("Binding task outside selected cohort")
    if not args.execute:
        print(json.dumps(dict(tasks=len(ids), captures=len(ids), arms=len(models)*len(arms)*len(ids),
                              models=models, strategies=arms, budget=config["budget"],
                              needs_catalog="needs" in arms and not args.knowledge)))
        return
    envs, identities = {}, {}
    for alias, prefix in models.items():
        env = dict(os.environ, FA_PORTABLE_API="1")
        for key in ("MODEL", "API_KEY", "BASE_URL"):
            env["LLM_" + key] = os.environ[prefix + "_" + key]
            env["EMBEDDING_" + key] = os.environ["EMBEDDING_" + key]
        envs[alias] = env
        identities[alias] = {key: env[key] for key in ("LLM_MODEL", "EMBEDDING_MODEL")}
        identities[alias]["endpoints_sha256"] = sha256(json.dumps(
            [env["LLM_BASE_URL"], env["EMBEDDING_BASE_URL"]]).encode()).hexdigest()
    from flowagent.library.library_loader_local import configured_registry
    registry = configured_registry(Path("experiments/config.yaml"))
    if registry.parent.name != "parrot":
        parser.error("Matrix requires the PARROT operator library")
    spec = dict(config=config, inputs=inputs, ids=ids, models=identities, revision=revision(),
                knowledge=digest(args.knowledge) if args.knowledge else None,
                registry=digest(registry))
    lock_protocol(root, spec)
    for tid in ids:
        base = root / tid
        capture = base / "capture"
        common = ["--split", config["split"], "--task-id", tid, "--data-root", str(args.data_root),
                  "--semantics", "guide", "--state", "selective", "--result-mode", "paired",
                  "--observation-budget", str(config["budget"]), "--generation", config.get("generation", "direct")]
        solve(capture, common + ["--capture-only"], envs[config["planner"]])
        if load(capture / "run.json")["status"] != "captured":
            continue
        if config.get("compact_binding"):
            common.append("--compact-binding")
        if args.knowledge:
            common.extend(["--contract-knowledge", str(args.knowledge)])
        if tid in bindings:
            save(base / "bindings.json", bindings[tid])
            common.extend(["--contract-bindings", str(base / "bindings.json")])
        for alias, env in envs.items():
            for trigger in arms:
                solve(base / alias / trigger, common + ["--observation-trigger", trigger], env, capture)
    print(json.dumps(summarize(root, spec)))


if __name__ == "__main__":
    main()
