"""Combine ONLY scored same-ID InfiAgent runs into a readable comparison table."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from experiments.runners.store import PROJECT_ROOT


def _flow_metrics(path: Path) -> dict[str, float]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows=list(csv.DictReader(handle))
    lookup = {row["metric"]: row["value"] for row in rows}
    values={}
    for key,name in (
        ("benchmark.strict_accuracy_by_question","strict_ABQ"),
        ("benchmark.coverage","coverage"),
        ("benchmark.strict_accuracy_by_sub_question","strict_UASQ"),
        ("benchmark.official_accuracy_proportional_by_sub_question","official_PASQ_nonempty")
    ):
        if key in lookup:
            values[name]=float(lookup[key])
    if "strict_ABQ" not in values:
        raise ValueError(f"Strict ABQ metric missing from {path}")
    return values


def aggregate(prefix: str, methods: list[str], phases: list[str],
              runs_root: Path=PROJECT_ROOT/"results/runs") -> tuple[Path, Path]:
    out=Path(runs_root) / (prefix+"_selections")
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for phase in phases:
        file=out/(phase+".json")
        if not file.exists():raise FileNotFoundError(file)
        ids=json.loads(file.read_text(encoding="utf-8"))
        for method in methods:
            name=f"{prefix}_{phase}_{method}"
            run_dir=Path(runs_root)/name
            if not run_dir.is_dir():
                raise FileNotFoundError(f"Run missing, no comparison generated: {run_dir}")
            if method in ("di","ifa","datawise"):
                found=json.loads((run_dir/"selection.json").read_text(encoding="utf-8"))
                if found != ids:raise ValueError(f"Task ID mismatch: {name}")
                scores=json.loads((run_dir/"metrics.json").read_text(encoding="utf-8"))
                values={
                    "strict_ABQ":scores["strict_accuracy_by_question"],
                    "strict_UASQ":scores["strict_accuracy_by_sub_question"],
                    "coverage":scores["coverage"],
                    "official_PASQ_nonempty":scores["official_accuracy_proportional_by_sub_question"]
                }
            else:
                manifest=json.loads((run_dir/"details/run.json").read_text(encoding="utf-8"))
                if manifest["task_ids"]!=ids:raise ValueError(f"Task ID mismatch: {name}")
                values=_flow_metrics(run_dir/"metrics.csv")
            rows.append({
                "phase":phase,"method":method,"run_id":name,
                "task_count":len(ids),**values
            })
    cols=["phase","method","run_id","task_count","strict_ABQ","strict_UASQ","coverage","official_PASQ_nonempty"]
    csv_path=out/"comparison.csv"
    md_path=out/"comparison.md"
    with csv_path.open("w",encoding="utf-8-sig",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)
    md=[
        "# InfiAgent 六方法同题对比："+prefix,"",
        "由已完成的冻结预测自动提取，所有方法必须同一个 phase 的**相同 ID 列表**；",
        "严格整题正确率 ABQ 的分母为全部选中题，绝不把只返回答案的子集当完整任务正确率。","",
        "| Phase | Method | N | Strict ABQ | Strict UASQ | Coverage |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        fmt=lambda k: f"{float(row[k]):.2%}" if k in row else "N/A"
        md.append(f"| {row['phase']} | {row['method']} | {row['task_count']} | "
                  f"{fmt('strict_ABQ')} | {fmt('strict_UASQ')} | {fmt('coverage')} |")
    md += ["",
        "**有效性边界**：一致题目和评估器不等于已证明相同基础模型与 token 预算。",
        "论文性能比较前必须核对 DI/IFA/Datawise 的实际模型配置及服务日志，",
        "不要将不同模型或 Datawise 原生附带 LLM reformat 的历史成绩混在同一主表。",""]
    md_path.write_text("\n".join(md),encoding="utf-8")
    return csv_path,md_path


def main(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument("--run-id-prefix",required=True)
    p.add_argument("--methods",nargs="+",default=[
        "direct_code","direct_code_repair","di","flowagent","ifa","datawise"])
    p.add_argument("--phase",choices=("smoke","pilot","all"),default="all")
    p.add_argument("--runs-root",type=Path,default=PROJECT_ROOT/"results/runs")
    a=p.parse_args(argv)
    files=aggregate(a.run_id_prefix,a.methods,
                    ["smoke","pilot"] if a.phase=="all" else [a.phase],a.runs_root)
    print("Comparison outputs:"," ".join(str(x) for x in files))
    return 0

if __name__=="__main__":
    raise SystemExit(main())
