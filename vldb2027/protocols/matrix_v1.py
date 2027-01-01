"""Formal display names and dispatch, independent of the frozen Batch 2.1 runner."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
MATRIX=ROOT/"protocols/formal_v1.json"


def load():
    cfg=json.loads(MATRIX.read_bytes())
    path=ROOT/"configs/experiments/vldb2027.json"
    if sha256(path.read_bytes().replace(b"\r\n",b"\n")).hexdigest()!=cfg["base_matrix_sha256_lf"]:
        raise ValueError("Frozen matrix mismatch")
    base=json.loads(path.read_bytes())
    for name,ds in cfg["datasets"].items():
        old=base["datasets"][name]
        expected=set(old["main"]+old.get("supplement",[])+old.get("ablations",[]))-{"direct-o","direct-o-stat"}
        if (len(ds["methods"])!=len(expected) or {r["id"] for r in ds["methods"]}!=expected
                or ds["split"]!=old["split"] or ds["count"]!=old["count"]):
            raise ValueError("Unexpected experiment set")
    return cfg


def main():
    cfg=load()
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dataset",choices=cfg["datasets"])
    cli.add_argument("--method",help="Internal ID or exact display name")
    cli.add_argument("--data-root",type=Path,default=ROOT/"data/raw")
    cli.add_argument("--output",type=Path)
    cli.add_argument("--ifa-python",type=Path)
    cli.add_argument("--smoke",action="store_true",help="Four stratified tasks for IFA, one for other methods")
    cli.add_argument("--execute",action="store_true")
    args=cli.parse_args()
    if args.execute and not (args.dataset and args.method and args.output):
        cli.error("Execution requires dataset, method and output")
    if args.method and not args.dataset:
        cli.error("Specify dataset with method")
    data=args.data_root.resolve()
    for name,ds in cfg["datasets"].items():
        if args.dataset and args.dataset!=name:
            continue
        selected=[r for r in ds["methods"] if not args.method or args.method in (r["id"],r["display"])]
        if not selected or (args.method and len(selected)!=1):
            cli.error("Method not in formal matrix")
        print(name,ds["split"],ds["count"],len(selected),flush=True)
        for row in selected:
            print(row["group"],row["display"],flush=True)
        if not args.execute:
            from benchmarks.load_datasets import create_benchmark
            bench=create_benchmark(name,dict(data_root=str(data),run_dir=str(ROOT)))
            tasks=list(bench.load_tasks(ds["split"]))
            if (len(tasks)!=ds["count"] or len({t.task_id for t in tasks})!=len(tasks)
                    or not all(Path(i.uri).is_file() for t in tasks for i in t.inputs)):
                raise ValueError("Dataset integrity check failed")
            continue
        out=args.output.resolve()/"formal-v1"
        row,=selected
        if row["id"]=="ifa":
            interpreter=args.ifa_python or os.getenv("IFA_PYTHON")
            if not interpreter:
                cli.error("Set IFA_PYTHON or --ifa-python to the dedicated interpreter")
            cmd=[str(Path(interpreter).resolve()),"-m","protocols.ifa_v1.run",
                 "--dev-four" if args.smoke else "--full-257",
                 "--output",out/("smoke" if args.smoke else "full")/"infiagent"/"ifa"]
        else:
            cmd=[sys.executable,ROOT/"scripts/run_vldb.py","--dataset",name,
                 "--method",row["id"],"--output",out]
            if args.smoke:
                cmd.extend(["--smoke","1"])
        subprocess.run([*cmd,"--execute","--data-root",data],cwd=ROOT,check=True)


if __name__=="__main__":
    main()
