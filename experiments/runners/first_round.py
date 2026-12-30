"""InfiAgent pilot: run, deterministic shared evaluation, one LLM report per method."""
from __future__ import annotations
import argparse
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from experiments.benchmarks.load_datasets import InfiAgentBenchmark
from experiments.runners.store import PROJECT_ROOT, RunStore

def append_event(run_dir: Path, run_id: str, event: str, **fields):
    payload=json.dumps({"event":event,**fields},ensure_ascii=False,default=str)
    store = RunStore(run_dir)
    path = store.logs_dir / "events.log" if store.compact_layout else run_dir / (run_id + ".log")
    with path.open("a",encoding="utf-8") as handle:
        handle.write(f"{datetime.now(timezone.utc).isoformat()} | [RUN_EVENT] {payload}\n")

def execute_pipeline(*,run_id:str,limit:int=30,parallel:int=10,
                     runs_root:Path=PROJECT_ROOT/"results"/"runs",subprocess_runner=None,method:str="flowagent"):
    if method not in {"flowagent", "direct_code", "direct_code_repair", "ifa", "di"}:
        raise ValueError("Invalid method")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}",run_id):
        raise ValueError("Invalid --run-id")
    if limit<=0 or not 1<=parallel<=10:raise ValueError("Invalid limit/parallel")
    run_dir=runs_root.resolve()/run_id
    if run_dir.exists():raise FileExistsError("Run ID already exists: "+str(run_dir))
    if subprocess_runner is None:
        from dotenv import load_dotenv
        load_dotenv(PROJECT_ROOT/".env",override=False)
        if not os.getenv("LLM_API_KEY"):
            raise RuntimeError("Missing LLM_API_KEY. Configure repository-root .env before 30-task run.")
    questions=InfiAgentBenchmark().run_data_path
    if subprocess_runner is None and not questions.exists():
        raise FileNotFoundError("Missing official raw InfiAgent checkout: " + str(questions))
    runner=subprocess_runner or subprocess.run
    def invoke(module,arguments):
        print(f"Stage: {module} | {run_id}",flush=True)
        result=runner([sys.executable,"-m",module,*arguments],cwd=str(PROJECT_ROOT),check=False)
        return int(result.returncode)
    code=invoke("experiments.runners.run",[
        "--benchmark","infiagent","--method",method,"--limit",str(limit),
        "--parallel",str(parallel),"--run-id",run_id,
        *(["--config",str(PROJECT_ROOT/"experiments"/"configs"/"baselines"/(method+"_summary.yaml"))]
          if method in {"direct_code", "direct_code_repair"} else []),
        "--runs-root",str(runs_root.resolve())])
    if code:
        if run_dir.is_dir():append_event(run_dir,run_id,"run_failed",exit_code=code)
        return code
    append_event(run_dir,run_id,"run_finished",method=method,limit=limit,parallel=parallel)
    code=invoke("experiments.runners.evaluate",[
        "--run-id",run_id,"--runs-root",str(runs_root.resolve()),
        "--parallel",str(parallel),"--no-llm-analysis"])
    append_event(run_dir,run_id,"evaluation_finished" if not code else "evaluation_failed",exit_code=code)
    if code:return code
    code=invoke("experiments.runners.report_md",[
        "--run-id",run_id,"--runs-root",str(runs_root.resolve())])
    append_event(run_dir,run_id,"report_finished" if not code else "report_failed",
                 exit_code=code,report=run_id+".md")
    store = RunStore(run_dir)
    log = store.logs_dir / "events.log" if store.compact_layout else run_dir / (run_id + ".log")
    print(f"Results: {run_dir}\nLog: {log}\nReport: {run_dir/(run_id+'.md')}")
    return code

def main(argv=None):
    p=argparse.ArgumentParser(description="InfiAgent: run -> evaluate -> LLM report")
    p.add_argument("--run-id",required=True)
    methods = p.add_mutually_exclusive_group()
    methods.add_argument("--method", choices=["flowagent", "direct_code", "direct_code_repair", "ifa", "di"], default=None)
    methods.add_argument("--methods", nargs="+", choices=["flowagent", "direct_code", "direct_code_repair", "ifa", "di"])
    p.add_argument("--limit",type=int,default=30)
    p.add_argument("--parallel",type=int,choices=range(1,11),default=10)
    p.add_argument("--runs-root",type=Path,default=PROJECT_ROOT/"results"/"runs")
    a=p.parse_args(argv)
    selected = a.methods or [a.method or "flowagent"]
    if len(set(selected)) != len(selected):
        p.error("duplicate methods")
    run_ids = [a.run_id + "_" + method if a.methods else a.run_id for method in selected]
    # Validate every destination before starting any paid inference.
    for run_id in run_ids:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", run_id):
            p.error("invalid --run-id")
        if (a.runs_root / run_id).exists():
            raise FileExistsError("Run ID already exists: " + run_id)
    from experiments.baselines.native_agents.method import PYTHONS
    for method in selected:
        if method in PYTHONS and not PYTHONS[method].is_file():
            raise FileNotFoundError(PYTHONS[method])
    codes = [execute_pipeline(run_id=run_id,method=method,limit=a.limit,parallel=a.parallel,runs_root=a.runs_root)
             for method, run_id in zip(selected, run_ids)]
    return next((code for code in codes if code), 0)

if __name__=="__main__":raise SystemExit(main())
