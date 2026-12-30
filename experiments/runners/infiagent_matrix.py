"""Six-way reproducible InfiAgent matrix with exact shared IDs and staged scoring.

From repo root:
 python -m experiments.runners.infiagent_matrix --phase all \
  --di-python <DI_PYTHON> --ifa-python <IFA_PYTHON> \
  --datawise-python <DATAWISE_PYTHON> --run-id-prefix ifa_round1

External environments must have their original framework dependencies installed.
Datawise HTTP server and its Docker executor must be started separately.
"""
from __future__ import annotations
import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from experiments.benchmarks.download import DATA_ROOT
from experiments.benchmarks.load_datasets import InfiAgentBenchmark
from experiments.runners.store import PROJECT_ROOT

ORDER = ("direct_code", "direct_code_repair", "di", "flowagent", "ifa", "datawise")
EXTERNAL = {"di", "ifa", "datawise"}
SMOKE_CASES = ("infiagent-0", "infiagent-6", "infiagent-7")


def read_tasks(data_root: Path) -> list[str]:
    ids = [task.task_id for task in InfiAgentBenchmark({"data_root": data_root}).load_tasks("dev")]
    if len(ids) != len(set(ids)) or len(ids) != 257:
        raise ValueError("Expected 257 unique official InfiAgent dev IDs")
    return ids


def selected_ids(phase: str, all_ids: list[str]) -> list[str]:
    if phase == "smoke":
        if not set(SMOKE_CASES) <= set(all_ids):
            raise ValueError("Missing fixed smoke IDs")
        return [id for id in all_ids if id in SMOKE_CASES]
    if phase == "pilot":
        return all_ids[:30]
    raise ValueError(phase)


def execute(*, methods: list[str], phases: list[str], prefix: str,
            python_map: dict[str, str], data_root: Path,
            runs_root: Path, parallel: int=10,
            subprocess_runner=subprocess.run, dry_run=False) -> list[dict]:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}", prefix):
        raise ValueError("Invalid --run-id-prefix")
    if not 1 <= parallel <= 10:
        raise ValueError("Expected 1..10 parallel tasks")
    all_ids = read_tasks(data_root)
    if len(methods) != len(set(methods)) or any(m not in ORDER for m in methods):
        raise ValueError("Unknown/duplicate methods")
    missing = [m for m in methods if m in EXTERNAL and not python_map.get(m)]
    if missing:
        raise ValueError("Provide external Python executable for: "+", ".join(missing))
    for m in methods:
        if m in EXTERNAL and subprocess_runner is subprocess.run and not Path(python_map[m]).is_file():
            raise FileNotFoundError(f"Missing {m} Python executable: {python_map[m]}")
    plan=[]
    for phase in phases:
        ids=selected_ids(phase, all_ids)
        for method in methods:
            run_id=f"{prefix}_{phase}_{method}"
            run_dir=runs_root / run_id
            if run_dir.exists():
                raise FileExistsError(f"Run already exists; use a new prefix: {run_dir}")
            plan.append({"phase":phase,"method":method,"run_id":run_id,"run_dir":run_dir,
                         "ids":ids,"parallel":1 if phase=="smoke" else parallel})
    print(f"Canonical data root: {data_root} | tasks: 257 | plans: {len(plan)}")
    for job in plan:
        print(f"  {job['run_id']}: {len(job['ids'])} IDs, parallel={job['parallel']}")
    if dry_run:
        return plan
    runs_root.mkdir(parents=True,exist_ok=True)
    selections=runs_root / (prefix + "_selections")
    selections.mkdir(exist_ok=True)
    for phase in phases:
        ids=selected_ids(phase,all_ids)
        selection_file=selections/(phase+".json")
        if selection_file.exists():
            previous=json.loads(selection_file.read_text(encoding="utf-8"))
            if previous!=ids:
                raise ValueError(f"Frozen {phase} selection mismatch; choose a new run-id-prefix")
        else:
            selection_file.write_text(json.dumps(ids,indent=2,ensure_ascii=False),encoding="utf-8")
    # Never read evaluator labels before methods finish; external scorer is separate.
    for job in plan:
        method=job["method"];run_id=job["run_id"];phase=job["phase"]
        if method in EXTERNAL:
            argv=[
                python_map[method],"-m","experiments.runners.infiagent_external",
                "--method",method,"--run-id",run_id,
                "--ids-file",str(selections/(phase+".json")),
                "--data-root",str(data_root),
                "--runs-root",str(runs_root),
                "--parallel",str(job["parallel"]),
            ]
        else:
            argv=[
                sys.executable,"-m","experiments.runners.run",
                "--benchmark","infiagent","--method",method,"--data-root",str(data_root),
                "--run-id",run_id,"--runs-root",str(runs_root),
                "--limit",str(len(job["ids"])),"--parallel",str(job["parallel"]),
                "--select",*job["ids"],
            ]
            if method in {"direct_code","direct_code_repair"}:
                argv.extend(["--config",str(PROJECT_ROOT/"experiments/configs/baselines"/(method+".yaml"))])
        print(f"\n=== {run_id} ===",flush=True)
        # Avoid printing credentials or raw user prompts, command contains only IDs.
        result=subprocess_runner(argv,cwd=str(PROJECT_ROOT),check=False)
        if result.returncode:
            raise RuntimeError(f"Run failed: {run_id} (exit code {result.returncode})")
        if method in EXTERNAL:
            evaluation=[
                sys.executable,"-m","experiments.runners.score_infiagent_external",
                "--run-dir",str(job["run_dir"]),
                "--data-root",str(data_root),
            ]
        else:
            evaluation=[
                sys.executable,"-m","experiments.runners.evaluate",
                "--run-id",run_id,"--runs-root",str(runs_root),"--no-llm-analysis",
            ]
        score=subprocess_runner(evaluation,cwd=str(PROJECT_ROOT),check=False)
        if score.returncode:
            raise RuntimeError(f"Evaluation failed: {run_id} (exit code {score.returncode})")
        print(f"[OK] {run_id} scored. Artifacts: {job['run_dir']}",flush=True)
    # Post-run report is derived from frozen scoring files only; the method
    # predictions never see Gold or scoring outcomes.
    from experiments.runners.aggregate_infiagent_matrix import aggregate
    comparison = aggregate(prefix, methods, phases, runs_root)
    print("Comparison:", *comparison, flush=True)
    return plan


def main(argv=None):
    p=argparse.ArgumentParser(description="InfiAgent six-way smoke/30-case comparison")
    p.add_argument("--phase",choices=("smoke","pilot","all"),default="all")
    p.add_argument("--methods",nargs="+",choices=ORDER,default=list(ORDER))
    p.add_argument("--run-id-prefix",default="ifa_r1")
    p.add_argument("--di-python",default=os.getenv("DI_PYTHON"))
    p.add_argument("--ifa-python",default=os.getenv("IFA_PYTHON"))
    p.add_argument("--datawise-python",default=os.getenv("DATAWISE_PYTHON"))
    p.add_argument("--parallel",type=int,choices=range(1,11),default=10)
    p.add_argument("--runs-root",type=Path,default=PROJECT_ROOT/"results/runs")
    p.add_argument("--data-root",type=Path,default=PROJECT_ROOT / DATA_ROOT)
    p.add_argument("--dry-run",action="store_true")
    a=p.parse_args(argv)
    try:
        from dotenv import load_dotenv
        load_dotenv(PROJECT_ROOT/".env",override=False)
    except ImportError:
        pass
    py={"di":a.di_python or os.getenv("DI_PYTHON"),
        "ifa":a.ifa_python or os.getenv("IFA_PYTHON"),
        "datawise":a.datawise_python or os.getenv("DATAWISE_PYTHON")}
    phases=["smoke","pilot"] if a.phase=="all" else [a.phase]
    execute(methods=a.methods,phases=phases,prefix=a.run_id_prefix,
            python_map=py,data_root=a.data_root.resolve(),
            runs_root=a.runs_root.resolve(),parallel=a.parallel,dry_run=a.dry_run)
    return 0

if __name__=="__main__":
    raise SystemExit(main())
