"""
将 FlowDSL 的 Lark 解析树转换为层次化 AST。
关键要素：子流程、算子调用、具名返回结果和数据引用。
"""


from lark import Transformer, Token
from typing import Dict, Any
import ast


class LiteralString(str):
    """A quoted DSL literal, distinct from an unquoted data reference."""


def _unique_pairs(items, label):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f'duplicate {label}: {key}')
        result[key] = value
    return result

class ASTBuilder(Transformer):
    """
    负责将 Lark 解析树转换为 Python 字典 (AST)。
    适配 DAG 语法：支持变量赋值 (t1 = op...) 和参数引用。
    """

    # === 基础结构 ===
    def start(self, children):
        return children[0]

    def analysis(self, children):
        analysis_name = str(children[0])
        flow_items = [child for child in children[1:] if isinstance(child, tuple)]
        main = next(
            child
            for child in children[1:]
            if isinstance(child, dict) and child.get("_node_type") == "main"
        )
        main = dict(main)
        main.pop("_node_type", None)
        return {
            "type": "analysis",
            "name": analysis_name,
            "flows": _unique_pairs(flow_items, 'flow'),
            "main": main,
        }

    def flow_definition(self, children):
        flow_name = str(children[0])
        if len(children) == 3:
            params, body = children[1] or [], children[2]
        else:
            params, body = [], children[1]
        body["params"] = list(params)
        return flow_name, body

    def param_list(self, children):
        return [str(child) for child in children]

    def hierarchical_flow_body(self, children):
        ops = next(child for child in children if isinstance(child, list))
        returns = next(
            child["returns"]
            for child in children
            if isinstance(child, dict) and "returns" in child
        )
        return {"ops": ops, "returns": returns}

    def main_block(self, children):
        statements = [
            child for child in children
            if isinstance(child, dict) and child.get("type") == "run"
        ]
        returns = {}
        for child in children:
            if isinstance(child, dict) and "returns" in child:
                returns = child["returns"]
        return {"_node_type": "main", "statements": statements, "returns": returns}

    def run_stmt(self, children):
        result_var = str(children[0])
        flow_name = str(children[1])
        args = (children[2] or {}) if len(children) > 2 else {}
        return {
            "type": "run",
            "result_var": result_var,
            "flow_name": flow_name,
            "args": args,
        }

    def return_stmt(self, children):
        return {"returns": children[0]}

    # === [关键修改] 算子语句处理 ===

    # 对应 BNF: op_stmt_list: op_stmt+
    def op_stmt_list(self, children):
        return children

    # 对应 BNF: op_stmt: assignment op
    def op_stmt(self, children):
        var_name, op_data = children
        op_data["result_var"] = var_name
        return op_data

    # 对应 BNF: assignment: IDENTIFIER "="
    def assignment(self, children):
        return str(children[0])

    # 对应 BNF: op: "op" IDENTIFIER "(" [arg_list] ")"
    def op(self, children):
        op_name = str(children[0])
        args = (children[1] or {}) if len(children) > 1 else {}
        return {
            "op_type": "call", # 标识这是一个函数调用
            "name": op_name,
            "args": args
        }

    # === 参数处理 ===

    def arg_list(self, children):
        return _unique_pairs(children, 'argument')

    def arg(self, children):
        return (str(children[0]), children[1])

    # === 值类型处理 ===

    def qualified_ref(self, children):
        return f"{children[0]}.{children[1]}"

    def true_value(self, children): return True
    def false_value(self, children): return False
    def null_value(self, children): return None

    def list(self, children): return children
    def object(self, children): return _unique_pairs(children, 'object key')
    def pair(self, children): return (children[0], children[1])
    def object_key(self, children): return str(children[0])

    # === Token 处理 ===

    def IDENTIFIER(self, token: Token) -> str:
        # 变量名或未加引号的标识符 (如 input=t1 中的 t1)
        return str(token.value)

    def STRING(self, token: Token) -> str:
        # 移除引号: "sept" -> sept
        return LiteralString(ast.literal_eval(token.value))

    def NUMBER(self, token: Token) -> (int | float):
        val = token.value
        return float(val) if any(marker in val.lower() for marker in ('.', 'e')) else int(val)
