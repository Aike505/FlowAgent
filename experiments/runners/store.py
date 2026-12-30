from __future__ import annotations

import csv
import hashlib
import json
import platform
import re
import secrets
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

from experiments.runners.schemas import Artifact, ResultSpec, RunConfig


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def stage_status(value: bool | None) -> str:
    return "N/A" if value is None else "pass" if value else "fail"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if line.strip():
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSONL at {path}:{line_no}") from exc
    return records


def write_csv(path: Path, records: list[dict[str, Any]]) -> None:
    """Write an Excel-friendly CSV, retaining structured cells as JSON."""
    fields = list(dict.fromkeys(key for record in records for key in record))
    if "task_id" in fields:
        fields.remove("task_id")
        fields.insert(0, "task_id")
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record in records:
            writer.writerow({key: json.dumps(value, ensure_ascii=False)
                             if isinstance(value, (dict, list, tuple)) else value
                             for key, value in record.items()})
    temporary.replace(path)


def load_usage(run_dir: Path) -> list[dict[str, Any]]:
    csv_path = run_dir / "usage.csv"
    if not csv_path.exists():
        legacy = run_dir / "usage.jsonl"
        return load_jsonl(legacy) if legacy.exists() else []
    with csv_path.open(encoding="utf-8-sig", newline="") as handle:
        records = list(csv.DictReader(handle))
    for record in records:
        for key, value in record.items():
            if key == "task_id":
                continue
            try:
                record[key] = json.loads(value) if value else None
            except (TypeError, json.JSONDecodeError):
                pass
    return records


def _redact(value: Any) -> Any:
    if isinstance(value, dict):
        redacted: dict[str, Any] = {}
        for key, child in value.items():
            lowered = str(key).lower()
            if any(token in lowered for token in ("api_key", "token", "secret", "password")):
                redacted[key] = "<redacted>"
            elif callable(child):
                redacted[key] = "<callable>"
            else:
                redacted[key] = _redact(child)
        return redacted
    if isinstance(value, (list, tuple)):
        return [_redact(item) for item in value]
    return value


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(PROJECT_ROOT), "rev-parse", "--short", "HEAD"],
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _git_worktree_dirty() -> bool | None:
    """记录运行时源码是否有未提交内容，避免把 HEAD 误认为完整源码。"""
    try:
        output = subprocess.check_output(
            ["git", "-C", str(PROJECT_ROOT), "status", "--porcelain", "--untracked-files=normal"],
            text=True,
        )
        return bool(output.strip())
    except (OSError, subprocess.CalledProcessError):
        return None


def _prediction_payload(result: ResultSpec) -> dict[str, Any]:
    """Keep predictions human-readable while preserving real output artifacts."""
    payload: dict[str, Any] = {
        "benchmark": result.benchmark,
        "task_id": result.task_id,
        "method": result.method,
        "status": result.status,
    }
    if result.answer is not None:
        payload["answer"] = result.answer
    if result.error:
        payload["error"] = result.error

    # DSL/trace files are diagnostics and already live under details/.
    # Keep only artifacts that are actual task outputs needed by evaluation.
    output_artifacts = [
        item
        for item in result.artifacts
        if item.kind not in {"flowdsl", "trace", "runtime"}
    ]
    if output_artifacts:
        payload["artifacts"] = [
            {
                "kind": item.kind,
                "uri": item.uri,
                "sha256": item.sha256,
                "media_type": item.media_type,
                **({"metadata": item.metadata} if item.metadata else {}),
            }
            for item in output_artifacts
        ]
    return payload


class RunStore:
    """Small, readable run store.

    results/runs/<benchmark>_<method>_<timestamp>_<id>/
        summary.json
        predictions.jsonl
        usage.csv            # only when usage exists
        metrics.csv          # created by evaluate.py
        task_metrics.csv
        <run-id>.md          # generated report
        details/
    """

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir.resolve()
        summary = self.run_dir / "summary.json"
        legacy = self.run_dir / "manifest.json"
        self.manifest_path = summary if summary.exists() or not legacy.exists() else legacy
        self.summary_path = self.run_dir / "summary.json"
        self.predictions_path = self.run_dir / "predictions.jsonl"
        self.inprogress_path = self.run_dir / "predictions.jsonl.inprogress"
        self.usage_path = self.run_dir / "usage.csv"
        self.usage_inprogress_path = self.run_dir / "usage.jsonl.inprogress"

    @property
    def details_dir(self) -> Path:
        path = self.run_dir / "details"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def compact_layout(self) -> bool:
        if not self.summary_path.exists():
            return False
        return json.loads(self.summary_path.read_text(encoding="utf-8")).get("layout") == "compact"

    @property
    def predictions_csv_path(self) -> Path:
        if not self.compact_layout:
            return self.run_dir / "predictions.csv"
        folder = self.details_dir / "exports"
        folder.mkdir(parents=True, exist_ok=True)
        return folder / "predictions.csv"

    @property
    def logs_dir(self) -> Path:
        path = self.details_dir / "logs" if self.compact_layout else self.details_dir
        path.mkdir(parents=True, exist_ok=True)
        return path

    def audit_path(self, name: str) -> Path:
        """新运行分组保存审计；历史运行仍使用原有位置。"""
        if not self.compact_layout:
            return self.run_dir / name
        folder = self.details_dir / "audits"
        folder.mkdir(parents=True, exist_ok=True)
        return folder / name

    @classmethod
    def create(
        cls,
        config: RunConfig,
        task_ids: Iterable[str],
        data_source: Mapping[str, Any],
        protocol_files: Mapping[str, Path] | None = None,
        runs_root: Path | None = None,
        run_id: str | None = None,
    ) -> "RunStore":
        root = (runs_root or PROJECT_ROOT / "results" / "runs").resolve()
        root.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        suffix = secrets.token_hex(3)
        if run_id is None:
            run_id = f"{config.benchmark}_{config.method}_{timestamp}_{suffix}"
        elif not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", run_id):
            raise ValueError("run_id must be 1-128 characters: letters, digits, dots, underscores or hyphens")
        run_dir = root / run_id
        run_dir.mkdir(parents=False, exist_ok=False)

        store = cls(run_dir)
        selected_task_ids = list(task_ids)

        # The top-level summary is deliberately short and readable.
        summary = {
            "run_id": run_id,
            "benchmark": config.benchmark,
            "method": config.method,
            "split": config.split,
            "status": "running",
            "layout": "compact",
            "tasks": {
                "total": len(selected_task_ids),
                "success": 0,
                "failed": 0,
            },
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        store._write_summary(summary)

        # Reproducibility/debug metadata belongs in details, not the summary.
        details = {
            "model_table_context_policy": "schema_summary_v1_no_rows",
            "task_ids": selected_task_ids,
            "config": _redact(config.to_dict()),
            "git_commit": _git_commit(),
            "git_worktree_dirty": _git_worktree_dirty(),
            "python": platform.python_version(),
            "data_source": dict(data_source),
            "protocol_files": {
                name: {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                for name, path in (protocol_files or {}).items()
            },
        }
        store.details_dir.joinpath("run.json").write_text(
            json.dumps(details, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        store.inprogress_path.touch(exist_ok=False)
        return store

    def _write_summary(self, summary: dict[str, Any]) -> None:
        target = self.summary_path
        temporary = target.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary.replace(target)
        self.manifest_path = target

    def _write_manifest(self, manifest: dict[str, Any]) -> None:
        self._write_summary(manifest)

    def append_prediction(self, result: ResultSpec) -> None:
        if self.predictions_path.exists():
            raise RuntimeError("Predictions are frozen and may not be appended")

        if result.trace and result.method in {"direct_code", "direct_code_repair"}:
            safe_id = "".join(c if c.isalnum() or c in "-_." else "_" for c in result.task_id)
            (self.details_dir / f"{safe_id}.execution.json").write_text(
                json.dumps({"task_id": result.task_id, "status": result.status,
                            "error": result.error, "trace": result.trace},
                           ensure_ascii=False, indent=2, default=str), encoding="utf-8")

        with self.inprogress_path.open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(_prediction_payload(result), ensure_ascii=False, sort_keys=True)
                + "\n"
            )
            handle.flush()

        if result.usage:
            usage_record = {"task_id": result.task_id, **dict(result.usage)}
            with self.usage_inprogress_path.open("a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(usage_record, ensure_ascii=False, sort_keys=True) + "\n"
                )
                handle.flush()

    def finalize(self) -> Path:
        if self.predictions_path.exists():
            raise FileExistsError(f"Frozen predictions already exist: {self.predictions_path}")

        self.inprogress_path.replace(self.predictions_path)
        records = load_jsonl(self.predictions_path)
        details_path = self.details_dir / "run.json"
        details = json.loads(details_path.read_text(encoding="utf-8"))
        details["predictions_sha256"] = hashlib.sha256(self.predictions_path.read_bytes()).hexdigest()
        details_path.write_text(json.dumps(details, ensure_ascii=False, indent=2), encoding="utf-8")
        failures = [item for item in records if item.get("status") != "success"]

        if self.usage_inprogress_path.exists():
            if self.usage_inprogress_path.stat().st_size:
                write_csv(self.usage_path, load_jsonl(self.usage_inprogress_path))
                self.usage_inprogress_path.unlink()
            else:
                self.usage_inprogress_path.unlink()

        summary = json.loads(self.summary_path.read_text(encoding="utf-8"))
        summary.update(
            {
                "status": "completed",
                "tasks": {
                    "total": len(records),
                    "success": len(records) - len(failures),
                    "failed": len(failures),
                },
                "completed_at": datetime.now(timezone.utc).isoformat(),
            }
        )
        if failures:
            summary["failed_task_ids"] = [item["task_id"] for item in failures]
        self._write_summary(summary)
        self.export_readable()
        return self.predictions_path

    def export_readable(self) -> None:
        """Export existing frozen results without invoking models or altering predictions."""
        from experiments.metrics import build_protocol_metrics

        results = self.load_results()
        stages = {row["task_id"]: row for row in
                  build_protocol_metrics(results, self.run_dir)["task_metrics"]}
        rows = []
        for record in load_jsonl(self.predictions_path):
            stage = stages[record["task_id"]]
            rows.append({**record,
                         "dsl_generated": stage_status(stage["dsl_generated"]),
                         "dsl_executable": stage_status(stage["dsl_executable"])})
        write_csv(self.predictions_csv_path, rows)
        usage = load_usage(self.run_dir)
        if usage:
            write_csv(self.usage_path, usage)

    def verify_completed(self) -> dict[str, Any]:
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        if manifest.get("status") != "completed":
            raise RuntimeError(f"Run is not complete: {self.run_dir}")
        if not self.predictions_path.exists():
            raise FileNotFoundError(self.predictions_path)
        details_path = self.details_dir / "run.json"
        details = json.loads(details_path.read_text(encoding="utf-8")) if details_path.exists() else {}
        expected = details.get("predictions_sha256")
        if expected and hashlib.sha256(self.predictions_path.read_bytes()).hexdigest() != expected:
            raise RuntimeError("Frozen predictions checksum mismatch")
        return {**manifest, **{key: details[key] for key in ("predictions_sha256", "protocol_files") if key in details}}

    def load_results(self) -> list[ResultSpec]:
        self.verify_completed()
        return [ResultSpec.from_dict(item) for item in load_jsonl(self.predictions_path)]

    def load_run_config(self) -> dict[str, Any]:
        """Read config from the clean v2 detail file, with legacy fallback."""
        details = self.run_dir / "details" / "run.json"
        if details.exists():
            payload = json.loads(details.read_text(encoding="utf-8"))
            return dict(payload.get("config", {}))

        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        return dict(manifest.get("config", {}))

    def selected_task_ids(self) -> list[str]:
        details = self.run_dir / "details" / "run.json"
        if details.exists():
            payload = json.loads(details.read_text(encoding="utf-8"))
            return [str(item) for item in payload.get("task_ids", [])]

        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        return [str(item) for item in manifest.get("task_ids", [])]
