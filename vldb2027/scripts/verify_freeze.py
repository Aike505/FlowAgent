"""Verify the immutable source tree, effective registries and public data.

Generate only from a clean algorithm commit. The manifest, experiment report,
paper and local outputs are not part of that commit's hash domain.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks.load_datasets import create_benchmark
from flowagent.library.library_loader_local import (
    OPERATOR_ROOT_DIR, _build_card, _resolve_operator_source, load_active_registry,
)
from flowagent.core.semantics.operator_contract import OperatorContract
from flowagent.utils.operator_utils import format_retrieval_text

MANIFEST = ROOT / "configs/freeze/vldb2027-batch21.json"
PATHS = ["flowagent", "experiments", "benchmarks", "baselines", "scripts", "evaluation",
         "tests", "configs", "pyproject.toml", "requirements.txt", "setup.py", "uv.lock",
         ":(exclude)configs/freeze/**"]


def git(*args, cwd=ROOT):
    return subprocess.check_output(["git", *args], cwd=cwd).decode("utf8").strip()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def hash_json(data):
    return sha(json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode())


def normalized(path):
    return sha(path.read_bytes().replace(b"\r\n", b"\n"))


def inventory(name):
    registry = OPERATOR_ROOT_DIR / name / "registry.yaml"
    base = registry.parent if name == "parrot" else OPERATOR_ROOT_DIR
    entries = []
    documents = []
    cards = {}
    for key, spec in load_active_registry(registry)["operators"].items():
        if not spec.get("expose", True):
            continue
        src = _resolve_operator_source(base, spec)
        card = _build_card(key, spec)
        contract = OperatorContract.from_card(card)
        cards[key] = card
        documents.append((key, format_retrieval_text(card)))
        entries.append(dict(name=key, description=card["description"], category=card["category"],
                            source=src.relative_to(ROOT).as_posix(), implementation=normalized(src),
                            card_sha256=hash_json(card), effect=contract.effect or "unknown",
                            inputs=contract.required_ports, outputs=contract.outputs))
    return dict(count=len(entries), registry_sha256=normalized(registry),
                implementation_sha256=hash_json([(e["name"], e["implementation"]) for e in entries]),
                cards_sha256=hash_json(cards),
                index_documents_sha256=sha(json.dumps(sorted(documents), ensure_ascii=False).encode()),
                operators=entries)


def data_version(data, name, spec):
    bench = create_benchmark(name, {"data_root":str(data), "run_dir":str(ROOT)})
    source = data/name/"repo"
    if git("status", "--porcelain", "--untracked-files=no", cwd=source):
        raise RuntimeError(f"{name}: modified benchmark checkout")
    if name == "parrot":
        files = [source/"src/agents/executor.py",source/"src/pipeline/operations.py"]
        files += [data/name/split/"benchmark.jsonl" for split in ("dev", "test")]
        files += [p for split in ("dev", "test") for role in ("inputs", "targets")
                  for p in (data/name/split/role).glob("*.csv")]
    elif name == "infiagent":
        folder = bench.run_data_path.parent
        files = [bench.run_data_path, folder/"da-dev-labels.jsonl", folder.parent/"eval_closed_form.py"]
        files.extend((folder/"da-dev-tables").glob("*.csv"))
    else:
        repo = data/name/"repo"
        files = [repo/"StatQA/mini-StatQA.json", repo/"prompt_wording.py",repo/"mappings.py",
                 repo/"utils.py",repo/"path.py",repo/"analyze_model_answer.py"]
        for suffix in ("Processed Dataset", "Metadata/Column Metadata"):
            files.extend((repo/"Data"/suffix).glob("*.csv"))
        files.extend((repo/"Data/Integrated Dataset/Dataset with Prompt/Test Set").glob("mini-StatQA*.csv"))
    records = [(f.relative_to(data).as_posix(), normalized(f)) for f in sorted(files, key=lambda p:p.as_posix())]
    return dict(commit=bench.actual_commit(), split=spec["split"], n=spec["count"],
                file_count=len(records), digest=hash_json(records))


def statqa_inventory(repo):
    import ast
    from experiments.main.statqa_catalog import catalog

    def literal(file, key):
        tree=ast.parse((repo/file).read_text(encoding="utf-8-sig"))
        return next(ast.literal_eval(x.value) for x in tree.body if isinstance(x,ast.Assign)
                    and any(getattr(t,"id",None)==key for t in x.targets))

    registry=OPERATOR_ROOT_DIR/"statqa/registry.yaml"
    data=json.loads(registry.read_text(encoding="utf8"))
    cards,digest=catalog(registry,literal("prompt_wording.py","PROMPT_CLASSIFICATION"))
    official=literal("mappings.py","tasks_to_methods")
    by_family={}
    for item in data["methods"]:
        by_family.setdefault(item["category"],[]).append(item["canonical_name"])
    if by_family!=official or data["revision"]!=git("rev-parse","HEAD",cwd=repo):
        raise ValueError("StatQA version or mapping mismatch")
    return dict(count=len(cards),registry_sha256=digest,implementation_sha256=None,
                execution_mode="selection_only",methods=official,cards_sha256=hash_json(data["methods"]),
                runtime_cards_sha256=hash_json(cards),selection_sha256=hash_json([
                    normalized(ROOT/"experiments/main"/f) for f in ("statqa_catalog.py","statqa_selection.py")]))


def snapshot(data):
    def config(name):
        return json.loads((ROOT/"configs/experiments"/(name+".json")).read_text(encoding="utf8"))
    cfg=config("vldb2027")
    cfg.update(flowagent=config("flowagent"),confirmation=config("batch2_confirmation"),
               statqa_dev21=config("statqa_dev21"),dev=config("vldb_dev"),
               sandbox_config=normalized(ROOT/cfg["sandbox"]),
               parrot_registry_config=normalized(ROOT/"configs/experiments/default.yaml"))
    libs={k:inventory(k) for k in ("daeval","parrot")}
    extra={p.name:normalized(p) for p in (OPERATOR_ROOT_DIR/"parrot/upstream").glob("*.py")}
    libs["parrot"]["upstream"]=extra
    libs["parrot"]["wrappers_sha256"]=libs["parrot"]["implementation_sha256"]
    libs["parrot"]["implementation_sha256"]=hash_json([libs["parrot"]["wrappers_sha256"],extra])
    libs["statqa"]=statqa_inventory(data/"statqa/repo")
    from flowagent.library.library_loader_local import configured_registry
    if (configured_registry(ROOT/"configs/experiments/default.yaml")!=OPERATOR_ROOT_DIR/"parrot/registry.yaml"
            or cfg["flowagent"]["datasets"]["statqa"]["catalog"]!="S2"
            or [v["count"] for v in libs.values()]!=[44,16,27]):
        raise RuntimeError("Unexpected library selection")
    if any(x["effect"]=="unknown" for x in libs["daeval"]["operators"]):
        raise RuntimeError("Undeclared analytical effect")
    core=["flowagent/core/"+p+".py" for p in ("task_planning/category_planner","table_summary",
          "table_profile","table_statistics","operator_retrieval/operator_selector","semantics/analytical_intent")]
    knowledge=normalized(ROOT/"flowagent/core/statistical_knowledge.json")
    domains={"daeval":["experiments/pilots/infiagent_direct_o_50.py","experiments/pilots/grammar_pilot.py",
                        "flowagent/core/answer/evidence_answer.py","flowagent/core/answer/slots.py",
                        "flowagent/core/answer/selection_validation.py","experiments/main/da_transfer.py"],
             "parrot":["experiments/main/parrot_direct_o.py","experiments/main/parrot_paper.py",
                        "experiments/pilots/grammar_pilot.py"],
             "statqa":["experiments/main/statqa_selection.py","experiments/main/statqa_catalog.py",
                       "experiments/main/statqa_public.py"]}
    for name,lib in libs.items():
        ds="infiagent" if name=="daeval" else name
        sources={p:normalized(ROOT/p) for p in core+domains[name]}
        if name=="statqa":
            sources["upstream/prompt_wording.py"]=normalized(data/"statqa/repo/prompt_wording.py")
        lib.update(registry=f"flowagent/library/operator_library/{name}/registry.yaml",
                   prompt_sources=sources,prompt_sha256=hash_json(sources),
                   knowledge_sha256=knowledge if name!="parrot" else None,
                   config_sha256=hash_json([ds,cfg]))
    return dict(config=cfg,config_sha256=hash_json(cfg),libraries=libs,
                embedding_index="process cache keyed by endpoint, model and sorted document digest",
                knowledge=knowledge,data={k:data_version(data,k,v) for k,v in cfg["datasets"].items()})


def verify_proof(status, proof):
    if status not in ("RC", "frozen"):
        raise SystemExit("Unknown release status")
    if status == "frozen" and not all(proof.get(k) is True for k in
            ("regression", "matrix_ready", "mechanisms", "validation", "revision_verified")):
        raise SystemExit("Release gates unmet")
    evidence = ROOT / "docs/VLDB_BATCH21_RESULTS.json"
    if (proof.get("evidence_file") != evidence.relative_to(ROOT).as_posix()
            or not evidence.is_file() or normalized(evidence) != proof.get("evidence_sha256_lf")):
        raise SystemExit("Missing or changed development evidence")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=ROOT/"data/raw")
    parser.add_argument("--generate", choices=["RC","frozen"])
    parser.add_argument("--evidence", type=Path)
    args = parser.parse_args()
    if git("status", "--porcelain", "--untracked-files=all", "--", *PATHS):
        raise SystemExit("Uncommitted changes in freeze scope")
    actual = snapshot(args.data_root.resolve())
    if args.generate:
        if not args.evidence:
            parser.error("Pass --evidence with validation summary")
        proof = json.loads(args.evidence.read_text(encoding="utf8"))
        verify_proof(args.generate, proof)
        record = dict(version="vldb2027-batch21", status=args.generate,
                      source=git("rev-parse","HEAD"), validation=proof,
                      historical_libraries={"default":inventory("default")}, **actual)
        MANIFEST.parent.mkdir(exist_ok=True)
        MANIFEST.write_text(json.dumps(record, ensure_ascii=False, indent=2)+"\n", encoding="utf8")
    expected = json.loads(MANIFEST.read_text(encoding="utf8"))
    verify_proof(expected["status"], expected["validation"])
    if not args.generate and git("status", "--porcelain", "--", MANIFEST.relative_to(ROOT).as_posix()):
        raise SystemExit("Uncommitted release manifest")
    source = expected["source"]
    if git("diff", "--name-only", source, "HEAD", "--", *PATHS):
        raise SystemExit("Source differs from frozen commit")
    mismatch = [k for k,v in actual.items() if hash_json(v) != hash_json(expected[k])]
    if mismatch:
        raise SystemExit("Freeze mismatch: " + ", ".join(mismatch))
    print("Verified", expected["status"], source, actual["config_sha256"])
    for k, value in actual["libraries"].items():
        print(k, value["count"], value["registry_sha256"])


if __name__ == "__main__":
    main()
