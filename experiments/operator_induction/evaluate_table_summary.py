"""Audit compact summaries against complete local CSV records without storing rows."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from flowagent.core.table_summary import get_table_summary, predict_table_summary, serialize_table_summary


def measure(selection: Path, output: Path) -> dict:
    selected = json.loads(selection.read_text(encoding="utf8"))["selected"]
    cases = []
    for entry in selected:
        path = Path(entry["path"])
        if not path.is_file():
            cases.append({"id": entry["id"], "status": "missing_source"})
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != entry["sha256"]:
            cases.append({"id": entry["id"], "status": "source_hash_mismatch"})
            continue
        try:
            frame = pd.read_csv(path)
            summary = get_table_summary(frame, path.name)
            schema = predict_table_summary({"available_fields": list(map(str, frame.columns)),
                "dtypes": {str(k): str(v) for k, v in frame.dtypes.items()}}, path.name)
            serialize = lambda obj: len(json.dumps(obj, ensure_ascii=False, default=str).encode("utf8"))
            # Serialization lengths are byte counts, not provider tokenizer costs.
            raw_bytes = serialize(frame.to_dict(orient="records"))
            safe_bytes = serialize(schema)
            value_bytes = len(serialize_table_summary(summary).encode("utf8"))
            cases.append({"id": entry["id"], "source_sha256": digest, "status": "ok",
                          "actual_rows": len(frame), "profile_rows": summary["shape"][0],
                          "row_count_matches": summary["shape"][0] == len(frame),
                          "scope": "complete_table", "column_count": len(frame.columns),
                          "raw_records_json_bytes": raw_bytes, "schema_json_bytes": safe_bytes,
                          "value_hint_json_bytes": value_bytes})
        except Exception as exc:
            cases.append({"id": entry["id"], "source_sha256": digest,
                          "status": "error", "error_type": type(exc).__name__})
    ok = [case for case in cases if case["status"] == "ok"]
    payload = {"experiment": "infiagent68_table_summary_byte_audit", "cases": cases,
               "selection_sha256": hashlib.sha256(selection.read_bytes()).hexdigest(),
               "tables_requested": len(selected), "tables_completed": len(ok),
               "row_count_matches": sum(case["row_count_matches"] for case in ok),
               "raw_records_json_bytes": sum(case["raw_records_json_bytes"] for case in ok),
               "schema_json_bytes": sum(case["schema_json_bytes"] for case in ok),
               "value_hint_json_bytes": sum(case["value_hint_json_bytes"] for case in ok),
               "limitations": "Serialization bytes, not tokens or downstream accuracy. Same-table descriptive audit."}
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = measure(args.selection, args.output)
    print(json.dumps({key: value for key, value in result.items() if key != "cases"}, ensure_ascii=False))
