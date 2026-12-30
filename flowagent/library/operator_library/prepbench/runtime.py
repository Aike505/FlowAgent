"""Bind original operators to public input and output locations."""
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

from .upstream.ir import Node, StepKind, _validate_node
from .upstream.flow_constraints import validate_script_constraints
from .upstream.operators.base import ExecutionContext

_CASE = ContextVar("prepbench_case", default=None)


@contextmanager
def case_workspace(inputs, result_dir, *, allow_script=False):
    token = _CASE.set((dict(inputs), Path(result_dir), allow_script))
    try:
        yield
    finally:
        _CASE.reset(token)


def invoke(kind, operator, inputs, params):
    params = dict(params)
    node = Node(id=kind, kind=StepKind(kind), inputs=[str(i) for i in range(len(inputs))], params=params)
    _validate_node(node)
    ok, message, _ = validate_script_constraints({"nodes": {kind: {"kind": kind, "params": params}}})
    if not ok:
        raise ValueError(message)
    case = _CASE.get()
    if kind == "script" and (case is None or not case[2]):
        raise ValueError("Script requires explicit permission in an isolated experiment environment")
    if kind == "input" and "path" in params:
        if case is None:
            raise ValueError("No public PrepBench input workspace")
        path = params["path"].replace("\\", "/")
        if path.startswith("inputs/"):
            path = path[7:]
        if path not in case[0]:
            raise ValueError("Input path is not a public case file")
        params["path"] = str(Path(case[0][path]).resolve())
    if kind == "output":
        if case is None:
            raise ValueError("No PrepBench output workspace")
        path = params["path"].replace("\\", "/")
        if path.startswith("result/"):
            path = path[7:]
        if Path(path).name != path or not path.endswith(".csv"):
            raise ValueError("Output must be a CSV filename in the result directory")
        params["path"] = str((case[1] / path).resolve())
    return operator.execute(kind, list(inputs), params, ExecutionContext())
