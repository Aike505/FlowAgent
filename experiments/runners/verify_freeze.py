from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any, Iterable

import yaml
from dotenv import dotenv_values


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = ROOT / "experiments/configs/flowagent_method_freeze_v1.yaml"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relative(path: Path) -> str:
    return path.resolve().relative_to(ROOT).as_posix()


def _registry() -> dict[str, Any]:
    path = ROOT / "results/evidence/operator_registry_history/legacy_registry.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _active_operator_files(registry: dict[str, Any]) -> list[Path]:
    files: list[Path] = []
    for name, card in registry["operators"].items():
        category = str(card["physical_category"])
        operator = str(card.get("physical_operator") or name)
        files.append(
            ROOT
            / "flowagent/library/operator_library"
            / category
            / "operators"
            / f"{operator}.py"
        )
    return files


def _glob_files(patterns: Iterable[str]) -> list[Path]:
    files: set[Path] = set()
    for pattern in patterns:
        files.update(path for path in ROOT.glob(pattern) if path.is_file())
    return sorted(files)


def boundary_files() -> list[Path]:
    registry = _registry()
    files = _glob_files(
        (
            "flowagent/core/**/*.py",
            "flowagent/execution/**/*.py",
            "flowagent/schemas/**/*.py",
            "flowagent/prompts/**/*.py",
            "experiments/baselines/flowagent/**/*.py",
            "experiments/benchmarks/load_evaluate.py",
            "experiments/runners/schemas.py",
            "experiments/runners/run.py",
            "experiments/runners/registry.py",
            "experiments/runners/verify_freeze.py",
            "flowagent/utils/dsl_plan_alignment.py",
            "flowagent/utils/operator_param_repair.py",
            "flowagent/utils/schema_grounding.py",
            "flowagent/utils/terminal_answer_alignment.py",
            "flowagent/utils/terminal_field_selector.py",
            "results/evidence/operator_registry_history/legacy_registry.yaml",
            "experiments/configs/dev12_regression_only_v1.yaml",
            "experiments/configs/flowagent_smoke_matrix_v1_2.yaml",
            "experiments/benchmarks/load_datasets.py",
            "pyproject.toml",
            "uv.lock",
        )
    )
    files.extend(_active_operator_files(registry))
    return sorted(set(files))


def _model_snapshot() -> dict[str, Any]:
    values = {**dotenv_values(ROOT / ".env"), **os.environ}
    base_url = str(values.get("LLM_BASE_URL") or "")
    embedding_url = str(values.get("EMBEDDING_BASE_URL") or base_url)
    return {
        "llm_model": str(values.get("LLM_MODEL") or ""),
        "llm_base_url_sha256": hashlib.sha256(base_url.encode()).hexdigest(),
        "temperature": 0.0,
        "enable_thinking": True,
        "embedding_model": str(values.get("EMBEDDING_MODEL") or ""),
        "embedding_base_url_sha256": hashlib.sha256(
            embedding_url.encode()
        ).hexdigest(),
    }


def _git_snapshot() -> dict[str, Any]:
    def run(*args: str) -> str:
        completed = subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True, check=False
        )
        return completed.stdout.strip()

    return {
        "head": run("rev-parse", "HEAD"),
        "dirty": bool(run("status", "--porcelain")),
        "note": "File-level hashes below are authoritative for this dirty research workspace.",
    }


def write_manifest(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    data["status"] = "frozen"
    data["model_snapshot"] = _model_snapshot()
    data["git_snapshot"] = _git_snapshot()
    data["files"] = {
        _relative(file): _sha256(file) for file in boundary_files()
    }
    path.write_text(
        yaml.safe_dump(data, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return data


def verify_manifest(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    errors: list[str] = []
    registry = _registry()
    operators = dict(registry.get("operators", {}))
    expected_count = int(data["operator_registry"]["expected_count"])
    if len(operators) != expected_count:
        errors.append(f"operator_count:{len(operators)}!={expected_count}")

    grouped: list[str] = []
    for group in registry.get("capability_groups", {}).values():
        grouped.extend(map(str, group.get("supported_operators", [])))
    if len(grouped) != len(set(grouped)):
        errors.append("capability_groups:duplicate_operator")
    if set(grouped) != set(operators):
        errors.append("capability_groups:registry_set_mismatch")

    for physical in _active_operator_files(registry):
        if not physical.is_file():
            errors.append(f"missing_active_implementation:{_relative(physical)}")

    retired = set(data["operator_registry"].get("retired_case_driven_operators", []))
    leaked = retired & set(operators)
    if leaked:
        errors.append(f"retired_operator_registered:{sorted(leaked)}")

    files = dict(data.get("files", {}))
    current_boundary = {_relative(file) for file in boundary_files()}
    if set(files) != current_boundary:
        errors.append("freeze_boundary_file_set_changed")
    for relative, expected_hash in files.items():
        file = ROOT / relative
        if not file.is_file():
            errors.append(f"missing_frozen_file:{relative}")
        elif _sha256(file) != expected_hash:
            errors.append(f"hash_mismatch:{relative}")

    if data.get("model_snapshot") != _model_snapshot():
        errors.append("model_snapshot_changed")

    policy_path = ROOT / str(data["dev12_policy"])
    policy = yaml.safe_load(policy_path.read_text(encoding="utf-8"))
    if policy.get("role") != "regression_only" or not policy.get("selection", {}).get(
        "tuning_prohibited"
    ):
        errors.append("dev12_policy_not_regression_only")

    scan_paths = [
        ROOT / "flowagent/core",
        ROOT / "flowagent/prompts",
        ROOT / "flowagent/utils/dsl_plan_alignment.py",
        ROOT / "experiments/baselines/flowagent",
        ROOT / "flowagent/library/operator_library",
    ]
    for literal in data.get("forbidden_method_literals", []):
        lowered = str(literal).lower()
        for target in scan_paths:
            candidates = [target] if target.is_file() else target.rglob("*")
            for candidate in candidates:
                if candidate.is_file() and candidate.suffix in {".py", ".yaml", ".yml"}:
                    if lowered in candidate.read_text(encoding="utf-8", errors="ignore").lower():
                        errors.append(
                            f"forbidden_literal:{literal}:{_relative(candidate)}"
                        )

    return {
        "freeze_id": data.get("freeze_id"),
        "status": "pass" if not errors else "fail",
        "operator_count": len(operators),
        "frozen_file_count": len(files),
        "errors": sorted(set(errors)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Capture or verify the FlowAgent freeze")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    manifest = args.manifest.resolve()
    if args.write:
        write_manifest(manifest)
    report = verify_manifest(manifest)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
