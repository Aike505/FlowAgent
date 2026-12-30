"""Run frozen operators through the repository FlowDSL executor, without an LLM."""
from __future__ import annotations

import inspect
import json
from pathlib import Path
import sys
import traceback

# The isolated worker has an explicit import root, not inherited PYTHONPATH.
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import pandas as pd
import yaml

from experiments.baselines.table_craft.common import check_code, digest, write_json
from experiments.baselines.table_craft.plan import render_answers


def execute(payload):
    from flowagent.library.library_loader_local import _build_card, validate_operator_contract
    from flowagent.core.execution.executor import DSLExecutor
    from flowagent.core.execution.validator import DSLValidator
    library = Path(payload["library"])
    frozen = json.loads((library / "freeze.json").read_text(encoding="utf-8"))
    for relative, sha in frozen["files"].items():
        if digest(library / relative) != sha:
            raise ValueError("Frozen library modified after admission")
    registry = yaml.safe_load((library / "library/registry.yaml").read_text(encoding="utf-8"))
    records, operators = [], {}
    for name, spec in registry["operators"].items():
        code = (library / "library/induced/operators" / (name + ".py")).read_text(encoding="utf-8")
        check_code(code, "execute")
        scope = {}
        exec(compile(code, name, "exec"), scope)
        function = scope["execute"]
        card = _build_card(name, spec)
        validate_operator_contract(name, card, function)
        def capture(df, _fn=function, _name=name, **params):
            value = _fn(df, **params)
            if not isinstance(value, dict) or set(value) != {"out_1"} or not isinstance(value["out_1"], pd.DataFrame):
                raise ValueError("Frozen operator violated DataFrame output contract")
            records.append({"operator": _name, "parameters": params,
                            "frame": value["out_1"].copy(deep=True)})
            return value
        capture.__signature__ = inspect.signature(function)
        operators[name] = {"card": card, "function": capture, "source_code": code,
                           "category": card["category"]}
    class StrictFrozenExecutor(DSLExecutor):
        def _resolve_column_args(self, args, df):
            return dict(args)  # no heuristic column substitution or online method repair
    class StrictValidator(DSLValidator):
        def validate_ast(self, dsl_ast, **kwargs):
            kwargs["auto_fix"] = False
            return super().validate_ast(dsl_ast, **kwargs)
    executor = StrictFrozenExecutor(operators, healing_mode="off", bounded_recovery=False)
    executor.validator = StrictValidator(operators)
    ast = executor.parser.parse(payload["dsl"])
    executor.validator.validate_ast(ast, auto_fix=False)
    table_path = Path(payload["table_path"])
    if digest(table_path) != payload["table_sha256"]:
        raise ValueError("Input hash mismatch")
    table = pd.read_csv(table_path)
    try:
        executor.run(payload["dsl"], {"input_table": table})
    except Exception as exc:
        return {"execution_success": False, "error": str(exc), "stage": "execution",
                "executed_steps": len(records), "runtime_trace": executor.last_trace}
    if len(records) != len(payload["plan"]["steps"]):
        raise ValueError("Executed calls differ from declared plan")
    frames, outputs = {}, []
    for step, record in zip(payload["plan"]["steps"], records):
        if step["operator"] != record["operator"]:
            raise ValueError("Unexpected execution order")
        frame = record.pop("frame")
        frames[step["id"]] = frame
        outputs.append({**record, "step": step["id"], "rows": len(frame),
                        "columns": list(frame.columns),
                        "preview": json.loads(frame.head(5).to_json(orient="records")),
                        "output_sha256": __import__("hashlib").sha256(
                            frame.to_json(orient="split", index=False).encode()).hexdigest()})
    try:
        answer, raw = render_answers(payload["plan"]["answers"], frames, payload["required_tags"])
        return {"execution_success": True, "answer": answer, "raw_answers": raw,
                "stage": "complete", "outputs": outputs, "runtime_trace": executor.last_trace}
    except Exception as exc:
        return {"execution_success": True, "error": str(exc), "stage": "answer_binding",
                "outputs": outputs, "runtime_trace": executor.last_trace}


if __name__ == "__main__":
    source, target = map(Path, sys.argv[1:3])
    try:
        result = execute(json.loads(source.read_text(encoding="utf-8")))
    except Exception as exc:
        result = {"execution_success": False, "error": str(exc), "stage": "static_or_worker",
                  "traceback": traceback.format_exc()}
    write_json(target, result)
    raise SystemExit(0 if result.get("answer") else 1)
