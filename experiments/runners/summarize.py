from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.runners.store import RunStore


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _flatten(value: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    output: dict[str, Any] = {}
    for key, child in value.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(child, dict):
            output.update(_flatten(child, name))
        elif isinstance(child, (str, int, float, bool)) or child is None:
            output[name] = child
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize completed, hash-verified experiment runs")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--runs-root", type=Path, default=PROJECT_ROOT / "results" / "runs")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results" / "metrics")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    configured_dirs: list[Path] = []
    if args.config:
        config = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
        configured_dirs = [Path(item) for item in config.get("run_dirs", [])]
    run_dirs = configured_dirs or [path.parent for path in args.runs_root.rglob("manifest.json")]

    rows: list[dict[str, Any]] = []
    for run_dir in sorted(set(path.resolve() for path in run_dirs)):
        store = RunStore(run_dir)
        try:
            manifest = store.verify_completed()
        except (FileNotFoundError, RuntimeError, ValueError):
            continue
        metric_files = sorted(
            run_dir.glob("metrics.v*.json"),
            key=lambda path: int(path.stem.split("v")[-1]),
        )
        if not metric_files:
            continue
        metrics = json.loads(metric_files[-1].read_text(encoding="utf-8"))
        rows.append(
            {
                "run_dir": run_dir.relative_to(PROJECT_ROOT).as_posix(),
                "run_id": manifest["run_id"],
                "benchmark": manifest["config"]["benchmark"],
                "method": manifest["config"]["method"],
                "split": manifest["config"]["split"],
                **_flatten(metrics.get("metrics", {}), "metrics"),
            }
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    json_path = args.output_dir / f"summary_{stamp}.json"
    csv_path = args.output_dir / f"summary_{stamp}.csv"
    json_path.write_text(json.dumps({"runs": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    columns = sorted({key for row in rows for key in row})
    with csv_path.open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Summarized {len(rows)} run(s): {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
