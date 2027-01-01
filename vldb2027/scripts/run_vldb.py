"""VLDB matrix. No service calls, execution or result writes without --execute."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks.load_datasets import create_benchmark
from experiments.runners.schemas import ResultSpec
from vldb_trace import complete_tags, measure

CONFIG = ROOT / "configs/experiments/vldb2027.json"
EXTERNAL = {"di", "datawise", "ifa"}
TRANSFER = {"Text-to-Pandas", "Text-to-Pipeline", "Pipeline-Agent"}
from flowagent.core.flow_config import ABLATIONS, canonical, resolve


def profile_flag(config):
    return "--extended-statistics" if config["profiling"]["extended_statistics"] else "--no-extended-statistics"


def effective_method(dataset, method, cfg):
    if method in TRANSFER | EXTERNAL | {"direct_code", "direct_code_repair","one-shot","stats-prompt"}:
        return None
    return resolve(dataset,method,extended=cfg["extended_override"],top_k=cfg["top_k"],
                   budget=cfg["observation_budget"],guidance=cfg["analytical_guidance"] if dataset=="infiagent" else None)



def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def save(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf8")
    temp.replace(path)


def guard(root, settings):
    root.mkdir(parents=True, exist_ok=True)
    path = root / "protocol.json"
    if path.exists():
        if read(path) != settings:
            raise ValueError(f"Different protocol in {root}")
    elif any(root.iterdir()):
        raise ValueError(f"Not a managed run: {root}")
    else:
        save(path, settings)


def invoke(args, timeout, env=None):
    # Child tools produce task artifacts. Do not persist process output with credentials.
    subprocess.run(list(map(str, args)), check=True, cwd=ROOT, timeout=timeout, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def child(module, *args):
    return [sys.executable, "-m", "experiments." + module, *args]


def da_flow(method, root, data, tasks, cfg, smoke):
    from vldb_compare import summarize
    flags = ["--full-dev"] if not smoke else ["--case-ids", *[t.task_id.split("-")[-1] for t in tasks]]
    if method == "direct-o-stat":
        flags += ["--statistics"]
    elif method != "direct-o":
        flags += ["--guide", "--variant", method if method in ABLATIONS else "full",
                  "--top-k", cfg["top_k"]]
        config = effective_method("infiagent",method,cfg)
        flags += [profile_flag(config),"--guidance",config["semantics"]["guidance"] or "D0"]
    invoke(child("pilots.infiagent_direct_o_50", "--daeval", "--output", root, "--data-root", data,
                 "--parallel", cfg["workers"], *flags), cfg["timeout_seconds"] * len(tasks))
    metrics = summarize(root, data)
    metrics["complete_tags"] = sum(complete_tags(
        read(root / "cases" / t.task_id.split("-")[-1] / "prediction.json")["answer"],
        t.output.names) for t in tasks)
    return metrics


def standalone(task, method, path, data, settings, timeout):
    ids = path.parent / "ids.json"
    save(ids, [task.task_id])
    base = ["--run-id", path.name, "--runs-root", path.parent, "--data-root", data, "--parallel", "1"]
    env = dict(os.environ)
    if method in EXTERNAL:
        cmd = [env[method.upper() + "_PYTHON"], "-m", "experiments.runners.infiagent_external",
               "--method", method, "--ids-file", ids, *base]
    else:
        env["FA_DIRECT_SANDBOX_IMAGE"] = settings["image"]
        cmd = child("runners.run", "--benchmark", "infiagent", "--method", method, "--split", "dev",
                    "--config", ROOT / f"configs/baselines/{method}.yaml", "--select", task.task_id,
                    "--limit", 1, *base)
    invoke(cmd, timeout, env)
    row, = map(json.loads, (path/"predictions.jsonl").read_text(encoding="utf8").splitlines())
    if row["task_id"] != task.task_id:
        raise ValueError("Wrong task")
    return row


def individual(dataset, method, tasks, split, bench, root, data, cfg, settings):
    timeout = cfg["timeout_seconds"]
    public = {}
    if method in ("one-shot", "stats-prompt"):
        from experiments.main.statqa_public import prompts, ARMS, generate
        public = {key: pair[ARMS.index(method)] for key, pair in prompts(bench.load_tasks(split), data)
                  if key in {task.task_id for task in tasks}}
    if method in TRANSFER and dataset == "infiagent":
        from experiments.main.da_transfer import predict

    def one(task):
        tid = task.task_id
        dest = root / tid
        dest.mkdir(exist_ok=True)
        done = dest / "record.json"
        if done.is_file():
            row=read(done)
            if row.get("task_id")!=tid:
                raise ValueError("Mismatched saved task")
            return row
        # Keep interrupted attempts intact. A completed failure counts and is never retried.
        path = dest / f"attempt-{time.time_ns()}"
        start = time.monotonic()
        row = {"task_id": tid, "status": "error"}
        try:
            args = ["--task-id", tid, "--split", split, "--data-root", data, "--output", path]
            if dataset == "parrot":
                flags = ["--result-mode", "reuse"]
                if method != "direct-o":
                    flags += ["--paper-method", method if method in TRANSFER else "FlowAgent",
                              "--paper-settings", json.dumps(settings), "--semantics", "guide",
                              "--state", "selective", "--observation-budget", cfg["observation_budget"],
                              "--variant", method if method in ABLATIONS else "full"]
                if method not in TRANSFER:
                    flags += [profile_flag(effective_method(dataset,method,cfg))]
                invoke(child("main.parrot_direct_o", *args, *flags), timeout)
                run = read(path/"run.json")
                row.update(status=run["status"], usage=run.get("usage"), error=run.get("error"),
                           metrics=read(path/"evaluation.json"))
                trace = read(path/"manifest.json")
                row["executions"] = len(trace["executions"])
                review = read(path/"review.json") if (path/"review.json").exists() else {}
                row["observations"] = len([e for e in review.get("semantics", {}).get("observations", [])
                                           if e["purpose"] != "result"])
            elif dataset == "statqa":
                if public:
                    item = generate((tid, method, public[tid]), path)
                    row.update(item, status="error" if item["error"] else "success")
                else:
                    effective=effective_method(dataset,method,cfg)
                    profile=effective["profiling"]
                    args.extend(["--catalog",effective["catalog"]])
                    if not profile["statistical_knowledge"]:
                        args.append("--no-statistical-knowledge")
                    if not profile["extended_statistics"]:
                        args.append("--no-observed-statistics")
                    invoke(child("main.statqa_selection", *args), timeout)
                    run = read(path/"run.json")
                    row.update(status=run["status"], usage=run["usage"], error=run.get("error"),
                               answer=read(path/"prediction.json"))
            elif method in TRANSFER:
                item = predict(task, method, bench.run_data_path.parent/"da-dev-tables", path, settings)
                row.update(status=item["status"], answer=item["answer"], error=item.get("error"),
                           usage={"llm_calls": len(item["calls"]),
                                  "total_tokens": sum(c["tokens"] or 0 for c in item["calls"])})
            else:
                item = standalone(task, method, path, data, settings, timeout)
                row.update({k: item.get(k) for k in ("status", "answer", "usage", "error")})
        except (subprocess.SubprocessError, OSError) as exc:
            row.update(error=type(exc).__name__, infrastructure=True)
        row.update(seconds=time.monotonic()-start, attempt=path.name)
        save(done, row)
        print(dataset, method, tid, row["status"], flush=True)
        return row

    with ThreadPoolExecutor(max_workers=1 if method in EXTERNAL else cfg["workers"]) as pool:
        first = one(tasks[0])
        if first.get("infrastructure") and len(tasks) > 1:
            raise RuntimeError("First worker failed. Inspect record.json and resolve before rerunning in a new root.")
        rows = [first, *pool.map(one, tasks[1:])]
    n = len(tasks)
    assert [r["task_id"] for r in rows] == [t.task_id for t in tasks]
    totals = {"tasks": n, "completed": sum(r["status"] == "success" for r in rows),
              "errors": [r["task_id"] for r in rows if r["status"] != "success"],
              "task_seconds": sum(r["seconds"] for r in rows)}
    for k in ("llm_calls", "input_tokens", "output_tokens", "total_tokens", "executions", "observations"):
        values = [r.get(k, (r.get("usage") or {}).get(k)) for r in rows]
        if all(isinstance(v, (int, float)) for v in values):
            totals[k] = sum(values)
    for key in ("embedding_calls","embedding_items","embedding_failed_ms","embedding_success_ms",
                "embedding_failures","embedding_retries"):
        totals[key]=sum((r.get("usage") or {}).get(key,0) for r in rows)
    if dataset == "parrot":
        for key in ("EA", "PV"):
            totals[key] = sum(r.get("metrics", {}).get(key, 0) or 0 for r in rows)/n
    else:
        results = [ResultSpec(dataset, r["task_id"], method, "success" if r.get("answer") else "error",
                              answer=r.get("answer") or None, error=r.get("error")) for r in rows]
        specs = {s.task_id:s for s in bench.load_eval_specs(split)}
        score = bench.evaluate(results, [specs[t.task_id] for t in tasks])
        save(root/"official.json", score)
        if dataset == "statqa":
            totals.update({k:v for k,v in score.items() if "accuracy" in k})
        else:
            totals["complete_tags"] = sum(complete_tags(r.get("answer"), t.output.names)
                                          for r, t in zip(rows, tasks, strict=True))
            items = score["task_metrics"]
            assert len(items) == n
            totals.update(abq=sum(r["task_strict_correct"] for r in items)/n,
                          pasq=sum(r["correct_sub_questions"]/r["total_sub_questions"] for r in items)/n,
                          uasq=sum(r["correct_sub_questions"] for r in items)/sum(r["total_sub_questions"] for r in items))
    return totals


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["infiagent","statqa","parrot"])
    parser.add_argument("--method", nargs="+")
    parser.add_argument("--smoke", type=int, choices=[1,2,3])
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--data-root", type=Path, default=ROOT/"data/raw")
    parser.add_argument("--output", type=Path, default=ROOT/"results/vldb2027")
    parser.add_argument("--extended-statistics",action=argparse.BooleanOptionalAction,default=None)
    parser.add_argument("--guidance",choices=["D0","D1","D2","D3"])
    args = parser.parse_args()
    if args.guidance and args.dataset!="infiagent":
        parser.error("Analytical guidance requires infiagent")
    if args.method:
        args.method=[canonical(m,args.dataset=="statqa") for m in args.method]
    cfg = read(CONFIG)
    cfg.update(extended_override=args.extended_statistics, analytical_guidance=args.guidance)
    data = args.data_root.resolve()
    settings = read(ROOT/cfg["sandbox"])["execution"]
    if (args.execute or args.method) and not args.dataset:
        parser.error("Specify a dataset")
    if args.execute and not args.method:
        parser.error("Name the methods explicitly")
    manifest = ROOT/"configs/freeze/vldb2027-batch21.json"
    if args.execute and not args.smoke and (not manifest.exists() or read(manifest)["status"] != "frozen"):
        parser.error("RC only. Resolve release gates before full execution.")
    if args.execute:
        from dotenv import load_dotenv
        load_dotenv(ROOT/".env", override=True)
        if os.getenv("LLM_MODEL") != cfg["model"] or os.getenv("EMBEDDING_MODEL") != cfg["embedding"]:
            raise ValueError("Model identity mismatch")
        os.environ.update(PYTHONUTF8="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
        if not args.smoke:
            invoke([sys.executable, ROOT/"scripts/verify_freeze.py", "--data-root", data], 600)
    for name, spec in cfg["datasets"].items():
        if args.dataset and name != args.dataset:
            continue
        methods = spec["main"] + spec.get("ablations", []) + spec.get("supplement", [])
        if args.method:
            if not set(args.method) <= set(methods) or len(args.method) != len(set(args.method)):
                parser.error("Invalid or duplicate method")
            methods = args.method
        for method in methods:
            if args.extended_statistics is not None and not args.method:
                parser.error("Select controlled methods for a statistics override")
            details = effective_method(name,method,cfg)
            if details is None and args.extended_statistics is not None:
                parser.error("Public baselines retain their original input protocol")
        split = spec["smoke"] if args.smoke else spec["split"]
        out = args.output.resolve() / (f"smoke-{args.smoke}" if args.smoke else "full") / name
        bench = create_benchmark(name, {"data_root":str(data), "run_dir":str(out)})
        tasks = list(bench.load_tasks(split, limit=args.smoke if args.smoke and name != "infiagent" else None))
        if args.smoke:
            if name == "infiagent":
                selected = read(CONFIG.with_name("vldb_dev.json"))["smoke"][:args.smoke]
                tasks = [t for t in tasks if int(t.task_id.split("-")[-1]) in selected]
            else:
                tasks = tasks[:args.smoke]
        ids = [t.task_id for t in tasks]
        if len(ids) != len(set(ids)) or len(ids) != (args.smoke or spec["count"]):
            raise ValueError(f"Invalid {name} denominator")
        if not all(Path(i.uri).is_file() for t in tasks for i in t.inputs):
            raise ValueError("Missing input")
        print(name, split, len(ids), "x", len(methods), methods, flush=True)
        if not args.execute:
            continue
        for method in methods:
            root = out / method
            if method in EXTERNAL and not Path(os.getenv(method.upper()+"_PYTHON","")).is_file():
                raise RuntimeError("Requires dedicated environment: "+method.upper()+"_PYTHON")
            guard(root, dict(ids=ids, split=split, config=cfg, execution=settings, method=method,
                             effective=effective_method(name,method,cfg),
                             data=bench.actual_commit(), source=subprocess.check_output(
                                 ["git","rev-parse","HEAD"], cwd=ROOT,text=True).strip()))
            start = time.monotonic()
            if name == "infiagent" and method not in TRANSFER | EXTERNAL | {"direct_code","direct_code_repair"}:
                summary = da_flow(method, root, data, tasks, cfg, args.smoke)
            else:
                summary = individual(name, method, tasks, split, bench, root, data, cfg, settings)
            if name != "statqa" and method in ABLATIONS | {"flowagent"}:
                summary["trace"] = measure(root)[0]
            summary["invocation_seconds"] = time.monotonic()-start
            save(root/"aggregate.json", summary)
            print(method, {k:v for k,v in summary.items() if isinstance(v,(int,float))}, flush=True)
            if summary.get("completed",1) == 0:
                raise RuntimeError(f"No successful predictions in {root}; retained entire denominator")


if __name__ == "__main__":
    main()
