ALLOW_STATS = False
"""Runs only inside the network-disabled disposable container."""
import base64
import time
import contextlib
import importlib
import io
import json
import sys

import numpy as np
import pandas as pd

ops = {}
for family, names in [
    ("table_query", "filter groupby join select sort topk union"),
    ("data_transformation", "cast deduplicate dropna explode pivot rename transpose unpivot wide_to_long"),
]:
    for name in names.split():
        mod = "flowagent.library.operator_library.parrot." + family + ".operators." + name
        ops[name] = importlib.import_module(mod).execute


def apply(tables, action):
    name = action["name"]
    if name == "statistics" and ALLOW_STATS:
        params = action["parameters"]
        df = tables[params["source_table"]]
        out = {}
        for alias, spec in params["metrics"].items():
            op, *cols = spec
            if op == "corr":
                out[alias] = df[cols[0]].corr(df[cols[1]])
            elif op in {"mean","sum","min","max","count","median","nunique","std","var"}:
                out[alias] = df[cols[0]].agg(op)
            else:
                raise ValueError("Unknown statistic")
        dest = params["result_table"]
        tables[dest] = pd.DataFrame([out])
        return dest
    if not isinstance(name, str) or name not in ops:
        raise ValueError(f"Unknown operator {name!r}. Choose one of {sorted(ops)}")
    if set(action) != {"name", "parameters"} or not isinstance(action["parameters"], dict):
        raise ValueError("Expected name and parameters")
    params = dict(action["parameters"])
    dest = params.pop("result_table")
    if not isinstance(dest, str) or not dest:
        raise ValueError("Missing result_table")
    if name in ("join", "union"):
        keys = [params.pop("left_table"), params.pop("right_table")]
    else:
        keys = [params.pop("source_table")]
    df = ops[name](*(tables[k].copy(deep=True) for k in keys), **params)["out_1"]
    tables[dest] = df
    return dest


def execute(tables, request):
    if "load" in request:
        tables.update({k: pd.read_csv(io.BytesIO(base64.b64decode(v)))
                       for k, v in request["load"].items()})
        return {"runtime": [sys.version.split()[0], pd.__version__, np.__version__]}
    if "code" in request:
        env = dict(tables, pd=pd, np=np)
        exec(request["code"], env)
        df = env["result"]
    elif "finish" in request:
        df = tables[request["finish"]]
    else:
        key = apply(tables, request["action"])
        df = tables[key]
        if request.get("profile"):
            return {"frame": json.loads(df.to_json(orient="split", date_format="iso", double_precision=15))}
        if request.get("observe"):
            return {"table": key, "shape": df.shape, "types": list(map(str, df.dtypes)),
                    "preview": df.head(10).to_csv(index=False)}
        return {"table": key}
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected a DataFrame")
    return {"csv": df.to_csv(index=False)}


if __name__ == "__main__":
    tables = {}
    for line in sys.stdin:
        started = time.perf_counter()
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                result = execute(tables, json.loads(line))
        except Exception as exc:
            result = {"error": f"{type(exc).__name__}: {exc}"[:750]}
        print(json.dumps({"result": result, "seconds": time.perf_counter() - started}), flush=True)
