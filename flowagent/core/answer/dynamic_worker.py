from __future__ import annotations

import argparse
import builtins
import json
import pickle
from pathlib import Path
from typing import Any

import pandas as pd


ALLOWED_IMPORT_ROOTS = {
    "typing",
    "math",
    "statistics",
    "numpy",
    "pandas",
    "scipy",
    "statsmodels",
    "sklearn",
}


def _restricted_import(
    name: str,
    globals: dict[str, Any] | None = None,
    locals: dict[str, Any] | None = None,
    fromlist: tuple[str, ...] = (),
    level: int = 0,
) -> Any:
    root = name.split(".", 1)[0]
    if root not in ALLOWED_IMPORT_ROOTS:
        raise ImportError(f"Dynamic operator import is not allowed: {name}")
    return builtins.__import__(name, globals, locals, fromlist, level)


def _safe_builtins() -> dict[str, Any]:
    allowed = {
        "abs",
        "all",
        "any",
        "bool",
        "dict",
        "enumerate",
        "Exception",
        "float",
        "int",
        "isinstance",
        "KeyError",
        "len",
        "list",
        "max",
        "min",
        "next",
        "range",
        "round",
        "set",
        "sorted",
        "str",
        "sum",
        "tuple",
        "TypeError",
        "ValueError",
        "zip",
    }
    result = {name: getattr(builtins, name) for name in allowed}
    result["__import__"] = _restricted_import
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--script", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--params", required=True)
    args = parser.parse_args()

    # Trusted worker code performs the only filesystem I/O. The generated code
    # receives a DataFrame and a restricted builtin set without open/exec/eval.
    with args.input.open("rb") as handle:
        frame = pickle.load(handle)
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Dynamic worker input must be a pandas DataFrame")

    source = args.script.read_text(encoding="utf-8")
    scope: dict[str, Any] = {"__builtins__": _safe_builtins(), "__name__": "run_local_dynamic"}
    exec(compile(source, str(args.script), "exec"), scope, scope)
    function = scope.get("execute")
    if not callable(function):
        raise ValueError("Dynamic script must define execute(df, **parameters)")
    result = function(frame, **json.loads(args.params))
    with args.output.open("wb") as handle:
        pickle.dump(result, handle, protocol=pickle.HIGHEST_PROTOCOL)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
