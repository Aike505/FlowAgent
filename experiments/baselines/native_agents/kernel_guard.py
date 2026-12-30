"""Typed notebook output channel for the summary-input baseline variants.

This is an information-display policy, not a security sandbox for hostile code.
Only envelopes emitted here are forwarded from notebook stdout to the model.
"""
import builtins
import json
import math
import numbers
import re

POLICY = "typed_scalar_feedback_v1"
_original_print = builtins.print
_state = {}


def public_value(value, *, name=None, depth=0):
    if depth > 4:
        return {"type": "nested_value", "raw_rows_exposed": 0}
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, numbers.Number):
        number = float(value)
        if not math.isfinite(number):
            return str(number)
        return int(value) if isinstance(value, numbers.Integral) else number
    # Check structural types before arbitrary repr/str conversion.
    if hasattr(value, "shape") and hasattr(value, "dtype"):
        return {"type": "array", "shape": list(value.shape), "dtype": str(value.dtype), "raw_rows_exposed": 0}
    if hasattr(value, "columns") and hasattr(value, "dtypes"):
        return {"type": "table", "row_count": len(value), "columns": [str(c) for c in value.columns],
                "dtypes": [str(t) for t in value.dtypes], "raw_rows_exposed": 0}
    if isinstance(value, dict):
        keys = {str(key) for key in value}
        if keys and keys.issubset(set(_state.get("columns", ()))):
            return {"type": "record", "columns": sorted(keys), "raw_rows_exposed": 0}
        return {str(key): public_value(child, name=str(key), depth=depth + 1)
                for key, child in list(value.items())[:64]}
    if isinstance(value, (list, tuple, set)):
        return {"type": "sequence", "length": len(value), "raw_rows_exposed": 0}
    if isinstance(value, str):
        # Categorical answers are allowed only under the declared output names.
        if name in _state.get("answer_names", ()) and len(value) <= 240 and "\n" not in value:
            return value
        matches = re.findall(r"@([A-Za-z_][A-Za-z0-9_]*)\[([^\[\]\r\n]{0,240})\]", value)
        if matches and all(key in _state.get("answer_names", ()) for key, _ in matches):
            return "\n".join("@" + key + "[" + child + "]" for key, child in matches)
        return {"type": "text", "characters": len(value), "raw_rows_exposed": 0}
    return {"type": type(value).__name__, "raw_rows_exposed": 0}


def emit_metric(name, value):
    """Explicit scalar feedback, including named categorical final answers."""
    payload = {str(name): public_value(value, name=str(name))}
    _original_print(_state["marker"] + json.dumps(payload, ensure_ascii=False))


def _safe_print(*args, **kwargs):
    # Respect file-directed output locally; it is never forwarded as stdout.
    if kwargs.get("file") is not None:
        return _original_print(*args, **kwargs)
    values = [public_value(arg) for arg in args]
    _original_print(_state["marker"] + json.dumps(values, ensure_ascii=False))


def install(marker, columns, answer_names):
    _state.update(marker=marker, columns=columns, answer_names=answer_names)
    builtins.print = _safe_print
    builtins.emit_metric = emit_metric
    try:
        shell = get_ipython()
    except NameError:
        return
    # Prevent the IPython display hook from returning an implicit last table.
    shell.display_pub.publish = lambda data, metadata=None, **kwargs: _safe_print(
        {"display": {"type": "display", "raw_rows_exposed": 0}})
    shell.displayhook.write_format_data = lambda *args, **kwargs: _safe_print(
        {"display": {"type": "display", "raw_rows_exposed": 0}})


def decode_feedback(text, marker):
    values = []
    for line in str(text).splitlines():
        if not line.startswith(marker):
            continue
        try:
            values.append(json.loads(line[len(marker):]))
        except ValueError:
            continue
    return json.dumps({"policy": POLICY, "outputs": values, "raw_rows_exposed": 0}, ensure_ascii=False)


def error_feedback(error_type, message=""):
    # Tracebacks can quote raw cell values; retain the exception class only.
    data = {"policy": POLICY, "error_type": str(error_type),
                       "hint": "Check code, schema and public constraints; print scalar diagnostics with emit_metric.",
                       "raw_rows_exposed": 0}
    if error_type in {"SyntaxError", "IndentationError"}:
        line = re.search(r"line (\d+)", str(message))
        if line:
            data["line"] = int(line[1])
        data["hint"] = "Return valid Python only. No bare @name[value] lines or trailing Markdown fences; use emit_metric(name, value)."
    return json.dumps(data)
