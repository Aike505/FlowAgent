"""
解析 FlowDSL，并根据算子卡片检查参数、输入输出和数据依赖。
关键要素：LALR 解析、AST 转换、静态语义检查。
"""


import json
import re
from typing import Any, Dict, Optional

import pandas as pd
from lark import Lark

from flowagent.utils.logger import logger
from flowagent.utils.operator_param_repair import repair_missing_required_args

from .ast_builder import ASTBuilder, LiteralString
from flowagent.core.dsl.grammar import DSL_GRAMMAR


class DSLValidator:
    """
    负责对解析后的 DSL AST 做两层校验：
    1. 参数级静态检查
    2. 层次化数据依赖与具名接口检查

    这里不针对单个算子名写特殊逻辑，而是统一依赖：
    - 算子 card / registry 中的 input_type 与参数定义
    - 实际算子函数自身的通用运行时约束
    """

    def __init__(self, all_operators: Dict):
        if isinstance(all_operators, list):
            logger.warning("[Validator] all_operators is a list, attempting to index by name...")
            self.all_ops_map = {op["card"]["name"]: op["card"] for op in all_operators}
        else:
            self.all_ops_map = {}
            for name, payload in all_operators.items():
                card = payload.get("card", payload) if isinstance(payload, dict) else payload
                self.all_ops_map[name] = card

        self.operators_spec = self._build_specs_from_cards(self.all_ops_map)
        self.parser = Lark(DSL_GRAMMAR, start="start", parser="lalr", transformer=ASTBuilder())
        logger.success(f"[DSL Validator] Specs built for {len(self.operators_spec)} operators.")

    def _build_specs_from_cards(self, all_operators: Dict) -> Dict:
        specs = {}
        type_map = {
            "str": str,
            "int": int,
            "float": float,
            "list": list,
            "dict": dict,
            "bool": bool,
        }

        for op_name, card in all_operators.items():
            spec = {"required": {}, "optional": {}, "input_ports": set()}
            raw_params = list(card.get("parameter_schema", card.get("parameters", card.get("args", []))))
            input_ports = list(card.get("input_ports", []))
            # Legacy test/operator payloads may still place multi-table ports in
            # parameters.  Normalized V1.3 Cards keep them separate.
            raw_params.extend(input_ports)
            spec["input_ports"] = {
                str(item.get("name"))
                for item in input_ports
                if isinstance(item, dict) and item.get("name")
            }

            for param in raw_params:
                if isinstance(param, str):
                    if ":" in param:
                        p_name, p_type_str = param.split(":", 1)
                        p_name = p_name.strip()
                        p_type_str = p_type_str.strip()
                    else:
                        p_name = param.strip()
                        p_type_str = "str"
                    param = {"name": p_name, "type": p_type_str}

                if param.get("name") in ["df", "input"]:
                    spec["input_ports"].add(param.get("name"))
                    continue
                if param.get("internal"):
                    continue

                param_name = param["name"]
                p_type_str = "list" if param.get("data_type") == "list[pd.DataFrame]" else param.get("type", "str")
                p_type = type_map.get(p_type_str, object)

                if param.get("optional", False) or "default" in param:
                    spec["optional"][param_name] = p_type
                else:
                    spec["required"][param_name] = p_type

            specs[op_name] = spec

        return specs

    def validate_code(
        self,
        dsl_code: str,
        auto_fix: bool = True,
        preflight: bool = False,
        tables: Optional[Dict[str, pd.DataFrame]] = None,
    ) -> Dict:
        dsl_ast = self.parser.parse(dsl_code)
        self.validate_ast(dsl_ast, auto_fix=auto_fix, preflight=preflight, tables=tables)
        return dsl_ast

    def ast_to_code(self, dsl_ast: Dict[str, Any]) -> str:
        if dsl_ast.get("type") != "analysis":
            raise ValueError("Expected a complete analysis AST")
        lines = [f"analysis {dsl_ast['name']} {{"]
        for flow_name, flow_body in dsl_ast.get("flows", {}).items():
            params = ", ".join(flow_body.get("params", []))
            lines.append(f"  flow {flow_name}({params}) {{")
            for op_data in flow_body.get("ops", []):
                prefix = f"    {op_data['result_var']} = "
                args = ", ".join(
                    f"{name}={self._format_hierarchical_value(value)}"
                    for name, value in op_data.get("args", {}).items()
                )
                lines.append(f"{prefix}op {op_data['name']}({args})")
            lines.extend(self._format_named_return(flow_body.get("returns", {}), indent="    "))
            lines.append("  }")

        lines.append("  main {")
        for statement in dsl_ast.get("main", {}).get("statements", []):
            args = ", ".join(
                f"{name}={self._format_hierarchical_value(value)}"
                for name, value in statement.get("args", {}).items()
            )
            lines.append(
                f"    {statement['result_var']} = run {statement['flow_name']}({args})"
            )
        main_returns = dsl_ast.get("main", {}).get("returns", {})
        if main_returns:
            lines.extend(self._format_named_return(main_returns, indent="    "))
        lines.append("  }")
        lines.append("}")
        return "\n".join(lines)

    def _format_named_return(self, returns: Dict[str, Any], indent: str) -> list[str]:
        lines = [f"{indent}return {{"]
        items = list(returns.items())
        for index, (name, value) in enumerate(items):
            suffix = "," if index < len(items) - 1 else ""
            lines.append(
                f"{indent}  {name}: {self._format_hierarchical_value(value)}{suffix}"
            )
        lines.append(f"{indent}}}")
        return lines

    def trace_ast(
        self,
        dsl_ast: Dict,
        tables: Optional[Dict[str, pd.DataFrame]] = None,
        stop_on_error: bool = False,
    ) -> list[Dict[str, Any]]:
        if dsl_ast.get("type") != "analysis":
            raise ValueError("Expected a complete analysis AST")
        contexts: list[Dict[str, Any]] = []
        for flow_name, flow_body in dsl_ast.get("flows", {}).items():
            for step_index, op_data in enumerate(flow_body.get("ops", []), 1):
                contexts.append(
                    {
                        "flow_name": flow_name,
                        "step_id": step_index,
                        "op_name": op_data.get("name"),
                        "result_var": op_data.get("result_var"),
                        "raw_args": dict(op_data.get("args", {})),
                        "consumed_vars": sorted(
                            {
                                reference.split(".", 1)[0]
                                for value in op_data.get("args", {}).values()
                                for reference in self._iter_reference_candidates(value)
                                if reference.split(".", 1)[0].startswith("t")
                            }
                        ),
                    }
                )
        return contexts

    def validate_ast(
        self,
        dsl_ast: Dict,
        auto_fix: bool = True,
        preflight: bool = False,
        tables: Optional[Dict[str, pd.DataFrame]] = None,
    ) -> bool:
        if dsl_ast.get("type") != "analysis":
            raise ValueError("Expected a complete analysis AST")
        try:
            for body in dsl_ast["flows"].values():
                self._reject_presentation_consumers(body.get("ops", []))
            has_changes = self._validate_hierarchical_ast(dsl_ast, auto_fix=auto_fix)
            if preflight:
                logger.debug("[DSL Validator] Runtime checks are performed by the execution graph.")

            if has_changes:
                logger.success("[DSL Validator] AST was auto-repaired (removed invalid params).")
            else:
                logger.success("[DSL Validator] AST is valid.")

            return True
        except Exception as exc:
            logger.error(f"[DSL Validator] Validation Failed | Error: {exc}")
            raise

    def _reject_presentation_consumers(self, ops):
        formatted = set()
        for op in ops:
            name, args = op.get("name"), op.get("args", {})
            ports = self.operators_spec.get(name, {}).get("input_ports", set()) | {"df", "input"}
            consumed = {reference.split(".", 1)[0]
                for key, value in args.items() if key in ports
                for reference in self._iter_reference_candidates(value)}
            if consumed & formatted:
                raise ValueError("format_output_values is presentation-only; its output cannot feed another operator")
            if name == "format_output_values":
                formatted.add(op.get("result_var"))

    @staticmethod
    def _reject_disabled_operator(op_name: str) -> None:
        if op_name == "python_analysis":
            raise ValueError(
                "Operator 'python_analysis' is disabled in the registered-only FlowAgent path"
            )

    def _validate_hierarchical_ast(self, dsl_ast: Dict[str, Any], auto_fix: bool) -> bool:
        flows = dsl_ast.get("flows", {})
        main = dsl_ast.get("main", {})
        if not flows:
            raise ValueError("Hierarchical analysis requires at least one Flow")
        if not main.get("statements"):
            raise ValueError("Hierarchical analysis requires at least one main run statement")

        has_changes = False
        flow_interfaces: dict[str, set[str]] = {}
        for flow_name, flow_body in flows.items():
            params = list(flow_body.get("params", []))
            if len(set(params)) != len(params):
                raise ValueError(f"Flow '{flow_name}' contains duplicate parameters")

            defined_vars: set[str] = set()
            consumed_params: set[str] = set()
            dependencies_by_var: dict[str, set[str]] = {}
            for op_data in flow_body.get("ops", []):
                op_name = op_data["name"]
                self._reject_disabled_operator(op_name)
                required_inputs = {p["name"] for p in self.all_ops_map.get(op_name, {}).get("input_ports", []) if p.get("required", True)}
                missing_inputs = required_inputs - op_data.get("args", {}).keys()
                if missing_inputs:
                    raise ValueError(f"Operator {op_name} missing required inputs: {sorted(missing_inputs)}")
                if not op_data.get("result_var"):
                    raise ValueError("Every operator call requires an assigned result")
                modified = self._validate_and_fix_single_operator(
                    op_name,
                    op_data.get("args", {}),
                    auto_fix,
                )
                has_changes = has_changes or modified
                self._validate_local_references(
                    flow_name,
                    op_data.get("args", {}),
                    params=set(params),
                    defined_vars=defined_vars,
                    input_ports=self.operators_spec.get(op_name, {}).get("input_ports", set()) | {"df", "input"},
                )
                dependencies: set[str] = set()
                for value in op_data.get("args", {}).values():
                    for reference in self._iter_reference_candidates(value):
                        if reference in params:
                            consumed_params.add(reference)
                        elif "." in reference:
                            root = reference.split(".", 1)[0]
                            if root in defined_vars:
                                dependencies.add(root)
                result_var = op_data.get("result_var")
                if result_var:
                    if result_var in defined_vars or result_var in params:
                        raise ValueError(
                            f"Flow '{flow_name}' redefines local variable '{result_var}'"
                        )
                    defined_vars.add(result_var)
                    dependencies_by_var[result_var] = dependencies

            returns = dict(flow_body.get("returns", {}))
            if not returns:
                raise ValueError(f"Flow '{flow_name}' requires a named return object")
            for field_name, reference in returns.items():
                if not re.fullmatch(r"[A-Za-z_]\w*", field_name):
                    raise ValueError(
                        f"Flow '{flow_name}' has invalid return field '{field_name}'"
                    )
                self._validate_flow_return_reference(
                    flow_name,
                    reference,
                    defined_vars,
                )
            unconsumed_params = sorted(set(params) - consumed_params)
            if unconsumed_params:
                raise ValueError(
                    f"Flow '{flow_name}' has unconsumed input parameters: "
                    f"{unconsumed_params}"
                )
            reachable_vars: set[str] = set()
            frontier = [
                str(reference).split(".", 1)[0]
                for reference in returns.values()
            ]
            while frontier:
                current = frontier.pop()
                if current in reachable_vars:
                    continue
                reachable_vars.add(current)
                frontier.extend(dependencies_by_var.get(current, ()))
            unreachable_vars = sorted(defined_vars - reachable_vars)
            if unreachable_vars:
                raise ValueError(
                    f"Flow '{flow_name}' contains operator outputs that cannot reach "
                    f"a declared return: {unreachable_vars}"
                )
            flow_interfaces[flow_name] = set(returns)

            completion = flow_body.get("completion_condition", {})
            required_outputs = set(completion.get("required_outputs", ()))
            if required_outputs and not required_outputs.issubset(returns):
                raise ValueError(
                    f"Flow '{flow_name}' completion outputs are not exported: "
                    f"{sorted(required_outputs - set(returns))}"
                )

        seen_runs: dict[str, str] = {}
        invoked_flows: set[str] = set()
        for statement in main.get("statements", []):
            if statement.get("type") != "run":
                raise ValueError("main only supports run statements")
            run_var = statement.get("result_var")
            flow_name = statement.get("flow_name")
            if run_var in seen_runs:
                raise ValueError(f"main redefines run variable '{run_var}'")
            if flow_name not in flows:
                raise ValueError(f"main invokes unknown Flow '{flow_name}'")
            expected_params = set(flows[flow_name].get("params", []))
            actual_params = set(statement.get("args", {}))
            if expected_params != actual_params:
                raise ValueError(
                    f"main arguments for Flow '{flow_name}' do not match its interface; "
                    f"expected={sorted(expected_params)}, actual={sorted(actual_params)}"
                )
            for value in statement.get("args", {}).values():
                self._validate_main_reference(value, seen_runs, flow_interfaces)

            seen_runs[run_var] = flow_name
            invoked_flows.add(flow_name)

        if invoked_flows != set(flows):
            raise ValueError(
                "Every Flow definition must be invoked at least once; "
                f"missing={sorted(set(flows) - invoked_flows)}"
            )

        for value in main.get("returns", {}).values():
            self._validate_main_reference(value, seen_runs, flow_interfaces)
            if isinstance(value, str) and value.startswith("contract."):
                raise ValueError("main return fields must reference a run result")
        return has_changes

    def _validate_local_references(
        self,
        flow_name: str,
        args: Dict[str, Any],
        params: set[str],
        defined_vars: set[str],
        input_ports: set[str] | None = None,
    ) -> None:
        for argument, value in args.items():
            for reference in self._iter_reference_candidates(value):
                root = reference.split(".", 1)[0]
                # Artifact edges and literal column names are separate contracts.
                if input_ports is not None and argument not in input_ports and root not in defined_vars:
                    continue
                if "." in reference:
                    root, _ = reference.split(".", 1)
                    if root.startswith("r") or root == "contract":
                        raise ValueError(
                            f"Flow '{flow_name}' cannot access cross-Flow reference '{reference}'"
                        )
                    if root not in defined_vars:
                        raise ValueError(
                            f"Flow '{flow_name}' uses unresolved local port '{reference}'"
                        )
                elif reference in params:
                    continue

    @staticmethod
    def _validate_flow_return_reference(
        flow_name: str,
        reference: Any,
        defined_vars: set[str],
    ) -> None:
        if not isinstance(reference, str) or "." not in reference:
            raise ValueError(
                f"Flow '{flow_name}' return values must reference an explicit t_i port"
            )
        root, _ = reference.split(".", 1)
        if root not in defined_vars:
            raise ValueError(
                f"Flow '{flow_name}' returns unresolved local port '{reference}'"
            )

    def _validate_main_reference(
        self,
        reference: Any,
        seen_runs: Dict[str, str],
        flow_interfaces: Dict[str, set[str]],
    ) -> None:
        if not isinstance(reference, str) or "." not in reference:
            raise ValueError(
                f"main arguments must use contract.<field> or r_i.<field>, got {reference!r}"
            )
        root, field = reference.split(".", 1)
        if root == "contract":
            if not field:
                raise ValueError("contract reference requires a field name")
            return
        if root.startswith("t"):
            raise ValueError(f"main cannot access local operator port '{reference}'")
        if root not in seen_runs:
            raise ValueError(f"main uses unresolved run result '{reference}'")
        source_flow = seen_runs[root]
        if field not in flow_interfaces[source_flow]:
            raise ValueError(
                f"Run result '{root}' from Flow '{source_flow}' does not expose field '{field}'"
            )

    def _iter_reference_candidates(self, value: Any):
        if isinstance(value, LiteralString):
            return
        if isinstance(value, str):
            if re.fullmatch(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)?", value):
                yield value
        elif isinstance(value, (list, tuple)):
            for item in value:
                yield from self._iter_reference_candidates(item)
        elif isinstance(value, dict):
            for item in value.values():
                yield from self._iter_reference_candidates(item)

    def _validate_and_fix_single_operator(self, op_name: str, kw_args: Dict, auto_fix: bool) -> bool:
        if op_name not in self.operators_spec:
            if op_name == "load_table":
                return False
            raise ValueError(f"Unknown Operator: '{op_name}'")

        spec = self.operators_spec[op_name]
        required_params = spec["required"]
        allowed_params = {**spec["required"], **spec["optional"]}
        is_modified = False

        if auto_fix:
            if repair_missing_required_args(op_name, kw_args):
                is_modified = True

        for param_name in required_params:
            if param_name not in kw_args:
                raise ValueError(f"Operator '{op_name}' missing required parameter: '{param_name}'")

        for arg_name, arg_val in kw_args.items():
            if arg_name in ["df", "input"]:
                continue

            if arg_name not in allowed_params:
                raise ValueError(
                    f"Operator '{op_name}' received unknown parameter: '{arg_name}'"
                )
            expected_type = allowed_params[arg_name]
            if arg_val is None:
                parameters = self.all_ops_map[op_name].get("parameter_schema", [])
                parameter = next((p for p in parameters if p.get("name") == arg_name), {})
                if parameter.get("nullable") or ("default" in parameter and parameter["default"] is None):
                    continue
            if expected_type == object:
                continue

            if isinstance(arg_val, str) and expected_type not in [str, bool]:
                continue

            if expected_type == bool and isinstance(arg_val, str):
                val_lower = arg_val.lower()
                if val_lower == "true":
                    kw_args[arg_name] = True
                    is_modified = True
                    continue
                if val_lower == "false":
                    kw_args[arg_name] = False
                    is_modified = True
                    continue

            if expected_type == float and isinstance(arg_val, int):
                continue

            if not isinstance(kw_args[arg_name], expected_type):
                raise TypeError(
                    f"Operator '{op_name}' parameter '{arg_name}' type mismatch. "
                    f"Expected {expected_type.__name__}, but got {type(arg_val).__name__} ('{arg_val}')"
                )

        return is_modified

    def _format_value(self, value: Any) -> str:
        if value is None:
            return 'null'
        if isinstance(value, str):
            return json.dumps(value, ensure_ascii=False)
        if isinstance(value, bool):
            return "true" if value else "false"
        if isinstance(value, list):
            return "[" + ", ".join(self._format_value(item) for item in value) + "]"
        if isinstance(value, dict):
            chunks = [f"{self._format_value(key)}: {self._format_value(val)}" for key, val in value.items()]
            return "{" + ", ".join(chunks) + "}"
        return str(value)

    def _format_hierarchical_value(self, value: Any) -> str:
        if isinstance(value, LiteralString):
            return self._format_value(value)
        if isinstance(value, str) and re.fullmatch(
            r"(?:contract|[tr]\d+)\.[A-Za-z_]\w*|[A-Za-z_]\w*",
            value,
        ):
            return value
        if isinstance(value, list):
            return "[" + ", ".join(self._format_hierarchical_value(item) for item in value) + "]"
        if isinstance(value, tuple):
            raise ValueError("Tuple literals are not part of FlowDSL; use a list")
        if isinstance(value, dict):
            chunks = [
                f"{self._format_hierarchical_value(key)}: "
                f"{self._format_hierarchical_value(item)}"
                for key, item in value.items()
            ]
            return "{" + ", ".join(chunks) + "}"
        return self._format_value(value)
