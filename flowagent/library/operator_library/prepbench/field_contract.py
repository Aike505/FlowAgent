"""Column availability inside a PrepBench Project. Never evaluate generated expressions."""
import ast

from .upstream.operators.expr import _rewrite_backtick_columns


class ProjectFieldError(ValueError):
    def __init__(self, stage, column, available, rename):
        self.detail = {"code": "project_missing_columns", "stage": stage, "column": column,
                       "available": available, "rename": rename}
        super().__init__(f"project {stage} missing column {column!r}; "
                         f"available={available!r}, rename={rename!r}")


def _reads(expr):
    """Only unconditional, literal df lookups. Leave dynamic and guarded reads to runtime."""
    try:
        tree = ast.parse(_rewrite_backtick_columns(expr), mode="eval")
    except (SyntaxError, RecursionError):
        return
    guarded = (ast.IfExp, ast.BoolOp, ast.Lambda, ast.comprehension, ast.NamedExpr)
    if any(isinstance(node, guarded) for node in ast.walk(tree)):
        return
    for node in ast.walk(tree):
        if (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name)
                and node.value.id == "df"):
            keys = node.slice.elts if isinstance(node.slice, ast.List) else [node.slice]
            for key in keys:
                if isinstance(key, ast.Constant) and type(key.value) in (str, int):
                    yield key.value


def project_columns(params, columns=None):
    """Return known output columns, or None when the schema depends on data."""
    if params.get("promote_row_to_header") is not None or params.get("on_error", "error") != "error":
        return None
    fields = list(columns) if columns is not None else None
    rename = params.get("rename") or {}
    if not isinstance(rename, dict):
        return None
    retired = set()

    def require(stage, col):
        if (col not in fields if fields is not None else col in retired):
            raise ProjectFieldError(stage, col, fields, rename)

    def add(col):
        retired.discard(col)
        if fields is not None and col not in fields:
            fields.append(col)

    select = params.get("select")
    if isinstance(select, list):
        selected = []
        for key in select:
            if key == "*":
                if fields is None:
                    return None
                selected.extend(fields)
            else:
                require("select", str(key))
                selected.append(str(key))
        fields = selected
    if fields is not None:
        rename = {int(k) if isinstance(k, str) and k.isdigit() and int(k) in fields else k: v
                  for k, v in rename.items()}
        fields = [rename.get(k, k) for k in fields]
    else:
        retired = {k for k in rename if k not in rename.values() and not str(k).isdigit()}

    for stage in ("compute", "cast", "map"):
        items = params.get(stage) or []
        if not isinstance(items, list):
            return None
        for i, item in enumerate(items):
            if not isinstance(item, dict):
                return None
            label = f"{stage}[{i}]"
            if stage != "compute" and isinstance(item.get("col"), str):
                require(label, item["col"])
            args = item.get("args") or {}
            if not isinstance(args, dict):
                return None
            expr = item.get("expr") if stage == "compute" else item.get("when", args.get("when"))
            if isinstance(expr, str):
                for col in _reads(expr):
                    require(label, col)
            if stage == "map" and item.get("op") in {"complete_calendar", "explode", "regex_extract"}:
                return None
            dest = item.get("as") if stage == "compute" else args.get("as")
            if isinstance(dest, str):
                add(dest)
    return None if params.get("expand") else fields
