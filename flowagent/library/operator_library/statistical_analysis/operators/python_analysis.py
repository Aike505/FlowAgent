"""Code-backed analysis operator (O2 hybrid).

Instead of forcing every analysis through a small fixed operator set, this
operator lets the backbone write a short pandas snippet for an analytical
sub-goal and executes it on the input DataFrame, returning the result as a
normal operator output. It recovers the expressiveness/reliability of free-form
code while keeping the step inside a traceable, validated DAG node (the operator
card can still wrap it with requirements/assumptions).
"""
import re
from typing import Any, Dict, Optional

import pandas as pd


def _strip_fence(text: str) -> str:
    t = (text or "").strip()
    if "```" in t:
        blocks = [p for i, p in enumerate(t.split("```")) if i % 2 == 1]
        if blocks:
            b = max(blocks, key=len).split("\n")
            if b and b[0].strip().lower() in ("python", "py"):
                b = b[1:]
            return "\n".join(b).strip()
    return t


PROMPT = """You are given a pandas DataFrame `df` (already loaded) with these
columns (use the exact names):
{schema}

Sample rows:
{sample}

Write a short Python snippet that computes the answer to the goal below and
assigns it to a variable named `result`. Use only `df`, `pd`, and `np`. Do not
read files, print, or import anything else.

Goal: {goal}
{fmt}
Return only the code."""


def execute(df: pd.DataFrame, goal: Optional[str] = None,
            answer_format: str = "", **kwargs) -> Dict[str, Any]:
    if df is None:
        raise ValueError("python_analysis requires an input DataFrame")
    if not goal:
        raise ValueError("python_analysis requires a `goal` (analytical sub-task)")

    from flowagent.utils.llm_caller import ModelClient
    import numpy as np

    fmt = f"Required answer format: {answer_format}" if answer_format else ""
    schema = ", ".join(f"{c} ({df[c].dtype})" for c in df.columns)
    sample = df.head(3).to_string(index=False)[:1200]
    code = _strip_fence(ModelClient().call(
        PROMPT.format(goal=goal, fmt=fmt, schema=schema, sample=sample)))

    # Basic guard: disallow obvious unsafe calls
    if re.search(r"\b(import\s+os|import\s+sys|open\s*\(|subprocess|eval\s*\(|exec\s*\()", code):
        raise ValueError("python_analysis: generated code contains a disallowed call")

    ns: Dict[str, Any] = {"df": df, "pd": pd, "np": np}
    try:
        exec(code, ns)  # noqa: S102 -- sandboxed research operator
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"python_analysis execution failed: {exc}")
    if "result" not in ns:
        raise ValueError("python_analysis: snippet did not assign `result`")

    res = ns["result"]
    if isinstance(res, pd.DataFrame):
        return {"out_1": res}
    if isinstance(res, pd.Series):
        return {"out_1": res.to_frame().T}
    return {"out_1": pd.DataFrame([{"result": res}])}
