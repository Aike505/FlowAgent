"""Verify the exact registry and implementations used by a frozen experiment."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "experiments/configs/operator_freeze_v0_2_60.json"


def snapshot(root: Path = ROOT) -> dict:
    relative = "flowagent/library/operator_library/active_opset_v0_2_60.yaml"
    # 历史清单使用旧路径作为键；原注册表保存在证据目录，不再作为活动入口。
    historical_registry = root / "results/evidence/operator_registry_history/baseline_registry.yaml"
    registry = yaml.safe_load(historical_registry.read_text(encoding="utf-8"))
    operators = registry["operators"]
    exposed = {name: spec for name, spec in operators.items() if spec.get("expose", True)}
    if len(exposed) != 60:
        raise ValueError(f"Frozen opset requires exactly 60 exposed operators, got {len(exposed)}")
    files = {relative: hashlib.sha256(historical_registry.read_bytes()).hexdigest()}
    grouped = [name for group in registry["capability_groups"].values() for name in group["supported_operators"]]
    if len(grouped) != len(set(grouped)) or set(grouped) != set(exposed):
        raise ValueError("Capability-group membership differs from frozen exposed operators")
    for name, spec in sorted(exposed.items()):
        path = f"flowagent/library/operator_library/{spec['physical_category']}/operators/{spec['physical_operator']}.py"
        files[path] = hashlib.sha256((root / path).read_bytes()).hexdigest()
    return {"version": registry["version"], "operator_count": 60,
            "categories": {k: len(v["supported_operators"]) for k, v in registry["capability_groups"].items()},
            "operators": sorted(exposed), "sha256": files}


def verify(root: Path = ROOT, manifest: Path = MANIFEST) -> dict:
    expected = json.loads(manifest.read_text(encoding="utf-8"))
    actual = snapshot(root)
    if actual != expected:
        changed = sorted(path for path in set(expected.get("sha256", {})) | set(actual["sha256"])
                         if expected.get("sha256", {}).get(path) != actual["sha256"].get(path))
        raise ValueError(f"Frozen operator snapshot differs: {changed}")
    return actual


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true", help="Create a NEW manifest; refuse overwriting an existing freeze")
    args = parser.parse_args()
    if args.write:
        with MANIFEST.open("x", encoding="utf-8") as handle:
            json.dump(snapshot(), handle, ensure_ascii=False, indent=2)
            handle.write("\n")
    else:
        verify()
    print("Verified historical registry and implementations against the frozen manifest")


if __name__ == "__main__":
    main()
