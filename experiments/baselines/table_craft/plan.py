"""Deterministically compile registered calls and bind computed cells to answers."""
from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
import inspect
import json
import math
import re

import pandas as pd


def compile_plan(plan, cards, selected):
    steps = plan.get("steps", [])
    if not isinstance(steps, list) or not 1 <= len(steps) <= 30:
        raise ValueError("Expected 1-30 operator steps")
    visited, lines = {"input_table"}, ["flow main {", "  use input_table"]
    for step in steps:
        sid, name = step["id"], step["operator"]
        source = step.get("input", "input_table")
        if not isinstance(sid, str) or not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_]*", sid) or sid in visited:
            raise ValueError("Duplicate/invalid step identifier")
        if source not in visited:
            raise ValueError(f"Input {source} must be an earlier step or input_table")
        if name not in selected or name not in cards:
            raise ValueError(f"Operator {name} is outside retrieved frozen library")
        params = step.get("parameters", {})
        if not isinstance(params, dict):
            raise ValueError("Operator parameters must be a JSON object")
        specs = {p["name"]: p for p in cards[name]["parameters"]}
        if set(params) - set(specs):
            raise ValueError(f"Unknown parameters for {name}: {sorted(set(params)-set(specs))}")
        required = {n for n, p in specs.items() if p.get("optional") is False or p.get("required") is True}
        if required - set(params):
            raise ValueError(f"Missing parameters: {sorted(required-set(params))}")
        args = [f"df={source}" if source == "input_table" else f"df={source}.out_1"]
        for key, value in params.items():
            if not re.fullmatch(r"[a-zA-Z_]\w*", key):
                raise ValueError("Invalid parameter identifier")
            if value is None:
                if key in required:
                    raise ValueError("Required parameter cannot be null")
                continue
            encoded = json.dumps(value, ensure_ascii=False, allow_nan=False)
            if "\\\"" in encoded or "\n" in str(value):
                raise ValueError("FlowDSL string literal cannot encode escaped quotes/newlines")
            args.append(f"{key}={encoded}")
        lines.append(f"  {sid} = op {name}({', '.join(args)})")
        visited.add(sid)
    lines.append("}")
    answers = plan.get("answers", [])
    if not answers or any(a.get("step") not in visited - {"input_table"} for a in answers):
        raise ValueError("Answers must bind computed operator outputs")
    return "\n".join(lines)


def render_answers(bindings, outputs, required_tags):
    tags = [b["tag"] for b in bindings]
    if len(tags) != len(set(tags)) or set(tags) != set(required_tags):
        raise ValueError("Answer tags must exactly cover public output names")
    raw, rendered = {}, {}
    for binding in bindings:
        frame = outputs[binding["step"]]
        if isinstance(frame, dict) and "columns" in frame:
            frame = pd.DataFrame(frame["data"], columns=frame["columns"])
        column = binding["column"]
        if column not in frame.columns:
            raise ValueError(f"Answer column {column!r} not produced")
        selector = binding.get("where", {})
        if not isinstance(selector, dict):
            raise ValueError("where must contain literal column/value equalities")
        for key, expected in selector.items():
            if key not in frame:
                raise ValueError(f"Selector field {key} missing")
            frame = frame.loc[frame[key] == expected]
        row = int(binding.get("row", 0))
        if not 0 <= row < len(frame):
            raise ValueError("Answer row outside computed output")
        value = frame.iloc[row][column]
        if hasattr(value, "item"):
            value = value.item()
        if pd.isna(value) or (isinstance(value, float) and not math.isfinite(value)):
            raise ValueError("Answer is missing/nonfinite")
        raw[binding["tag"]] = value
        if "labels" in binding:
            raise ValueError("Literal answer remapping is disabled; bind the computed cell directly")
        decimals = binding.get("decimals")
        if decimals is not None:
            if not isinstance(decimals, int) or not 0 <= decimals <= 12:
                raise ValueError("decimals outside [0,12]")
            value = format(Decimal(str(value)).quantize(Decimal(1).scaleb(-decimals),
                           rounding=ROUND_HALF_UP), f".{decimals}f")
        elif isinstance(value, bool):
            value = str(value).lower()
        rendered[binding["tag"]] = str(value)
    return "\n".join(f"@{tag}[{rendered[tag]}]" for tag in required_tags), raw
