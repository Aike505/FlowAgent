"""Parse a small FlowDSL workflow and execute its single count operator."""
import json
from pathlib import Path


def demo():
    from lark import Lark
    import pandas as pd
    from flowagent.core.dsl.grammar import DSL_GRAMMAR
    from flowagent.core.execution.ast_builder import ASTBuilder
    from flowagent.library.operator_library.table_query.operators.count_rows import execute
    data = Path(__file__).resolve().parents[1] / "data"
    program = (data / "samples/count.flowdsl").read_text(encoding="utf8")
    frame = pd.DataFrame(json.loads((data / "samples/rows.json").read_text()))
    ast = ASTBuilder().transform(Lark(DSL_GRAMMAR, parser="lalr").parse(program))
    if ast["type"] != "analysis" or ast["name"] != "row_count":
        raise ValueError("Unexpected sample")
    step, = ast["main"]["statements"]
    flow = ast["flows"][step["flow_name"]]
    op, = flow["ops"]
    operators = {"count_rows": execute}
    inputs = {"contract.table": frame}
    bindings = {k: inputs[v] for k, v in step["args"].items()}
    kwargs = {k: bindings[v] for k, v in op["args"].items()}
    outputs = operators[op["name"]](**kwargs)
    target, port = flow["returns"]["result"].split(".")
    if target != op["result_var"]:
        raise ValueError("Invalid return binding")
    result = outputs[port]
    print(json.dumps({"workflow": ast["name"], "count": int(result.iloc[0, 0])}))


if __name__ == "__main__":
    demo()
