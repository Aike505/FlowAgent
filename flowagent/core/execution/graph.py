from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Mapping
from flowagent.core.execution.ast_builder import LiteralString


@dataclass(frozen=True)
class ArtifactBinding:
    kind: str
    declared_reference: str = ""
    producer_node: str = ""
    output_port: str = "out_1"
    contract_name: str = ""
    literal: Any = None
    members: tuple[ArtifactBinding, ...] = ()

    def leaves(self):
        return self.members if self.kind == 'collection' else (self,)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ExecutionEdge:
    producer_node: str
    output_port: str
    consumer_node: str
    input_port: str
    declared_reference: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ExecutionNode:
    node_id: str
    runtime_invocation_id: str
    run_var: str
    flow_name: str
    local_index: int
    result_var: str
    operator_name: str
    raw_args: dict[str, Any]
    bindings: dict[str, ArtifactBinding]
    dependencies: set[str] = field(default_factory=set)
    expected_output_fields: dict[str, tuple[str, ...]] = field(default_factory=dict)
    expected_output_dtypes: dict[str, dict[str, str]] = field(default_factory=dict)
    expected_keys: dict[str, tuple[str, ...]] = field(default_factory=dict)
    expected_grain: dict[str, tuple[str, ...]] = field(default_factory=dict)
    order_index: int = 0

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["dependencies"] = sorted(self.dependencies)
        return payload


@dataclass
class ExecutionGraph:
    analysis_name: str
    nodes: dict[str, ExecutionNode]
    edges: list[ExecutionEdge]
    run_returns: dict[str, dict[str, ArtifactBinding]]
    run_to_flow: dict[str, str]
    run_order: list[str]
    main_returns: dict[str, ArtifactBinding]

    def children(self, node_id: str, output_port: str | None = None) -> set[str]:
        return {
            edge.consumer_node
            for edge in self.edges
            if edge.producer_node == node_id
            and (output_port is None or edge.output_port == output_port)
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "analysis_name": self.analysis_name,
            "nodes": [self.nodes[key].to_dict() for key in self.ordered_node_ids()],
            "edges": [edge.to_dict() for edge in self.edges],
            "run_returns": {
                run_var: {name: binding.to_dict() for name, binding in values.items()}
                for run_var, values in self.run_returns.items()
            },
            "run_to_flow": dict(self.run_to_flow),
            "run_order": list(self.run_order),
            "main_returns": {
                name: binding.to_dict() for name, binding in self.main_returns.items()
            },
        }

    def ordered_node_ids(self) -> list[str]:
        return [
            node.node_id
            for node in sorted(self.nodes.values(), key=lambda item: item.order_index)
        ]


class ExecutionGraphCompiler:
    """Compile hierarchical FlowDSL AST into one explicit invocation-level DAG."""

    def __init__(
        self,
        operators: Mapping[str, Mapping[str, Any]],
        planning_trace: Mapping[str, Any] | None = None,
    ) -> None:
        self.operators = operators
        self.planning_trace = dict(planning_trace or {})

    def compile(self, dsl_ast: Mapping[str, Any]) -> ExecutionGraph:
        flows = dict(dsl_ast["flows"])
        nodes: dict[str, ExecutionNode] = {}
        edges: list[ExecutionEdge] = []
        run_returns: dict[str, dict[str, ArtifactBinding]] = {}
        run_to_flow: dict[str, str] = {}
        run_order: list[str] = []
        order_index = 0

        for statement in dsl_ast["main"]["statements"]:
            run_var = str(statement["result_var"])
            flow_name = str(statement["flow_name"])
            invocation_id = run_var
            flow_body = flows[flow_name]
            run_to_flow[run_var] = flow_name
            run_order.append(run_var)

            parameter_bindings = {
                name: self._main_binding(value, run_returns)
                for name, value in statement.get("args", {}).items()
            }
            local_outputs: dict[str, str] = {}
            expected_states = self._expected_states(flow_name, flow_body)

            for local_index, op_data in enumerate(flow_body.get("ops", []), 1):
                # 同一个 Flow 可以多次调用，因此节点标识包含本次 run 变量和局部结果变量。
                order_index += 1
                result_var = str(op_data["result_var"])
                node_id = f"{invocation_id}/{result_var}"
                operator_name = str(op_data["name"])
                raw_args = dict(op_data.get("args", {}))
                bindings: dict[str, ArtifactBinding] = {}
                card = dict(self.operators.get(operator_name, {}).get("card", {}))
                collection_ports = {p["name"] for p in card.get("input_ports", [])
                                    if p.get("data_type") == "list[pd.DataFrame]"}
                for argument, value in raw_args.items():
                    if argument in collection_ports:
                        if not isinstance(value, list):
                            raise ValueError(f"{operator_name}.{argument} requires a list of references")
                        members = tuple(self._local_binding(v, parameter_bindings=parameter_bindings,
                                                            local_outputs=local_outputs) for v in value)
                        if any(m.kind not in {"contract", "node_output"} for m in members):
                            raise ValueError(f"{operator_name}.{argument} contains a non-artifact value")
                        bindings[argument] = ArtifactBinding(kind="collection", members=members)
                    else:
                        bindings[argument] = self._local_binding(
                            value, parameter_bindings=parameter_bindings, local_outputs=local_outputs)
                required_ports = {p["name"] for p in card.get("input_ports", []) if p.get("required", True)}
                if required_ports - bindings.keys():
                    raise ValueError(f"Operator {operator_name} missing required inputs: {sorted(required_ports - bindings.keys())}")

                dependencies = {
                    binding.producer_node
                    for group in bindings.values()
                    for binding in group.leaves()
                    if binding.kind == "node_output"
                }
                state = expected_states.get((local_index, operator_name), {})
                # 4.3 producer contracts come from the Operator Card, not
                # from a mechanically exact copy of 4.2's predicted state.
                # Predicted pass-through fields remain a separate planning
                # consistency signal and must not cause runtime false alarms.
                fields = tuple(str(value) for value in card.get("produced_fields", ()))
                dtypes = {
                    str(name): str(dtype)
                    for name, dtype in dict(state.get("dtypes", {})).items()
                }
                keys = tuple(str(value) for value in state.get("keys", ()))
                grain = tuple(str(value) for value in state.get("grain", ()))
                node = ExecutionNode(
                    node_id=node_id,
                    runtime_invocation_id=invocation_id,
                    run_var=run_var,
                    flow_name=flow_name,
                    local_index=local_index,
                    result_var=result_var,
                    operator_name=operator_name,
                    raw_args=raw_args,
                    bindings=bindings,
                    dependencies=dependencies,
                    expected_output_fields={"out_1": fields} if fields else {},
                    expected_output_dtypes={"out_1": dtypes} if dtypes else {},
                    expected_keys={"out_1": keys} if keys else {},
                    expected_grain={"out_1": grain} if grain else {},
                    order_index=order_index,
                )
                nodes[node_id] = node
                local_outputs[result_var] = node_id

                for argument, group in bindings.items():
                    for binding in group.leaves():
                        if binding.kind == "node_output":
                            edges.append(
                                ExecutionEdge(
                                    producer_node=binding.producer_node,
                                    output_port=binding.output_port,
                                    consumer_node=node_id,
                                    input_port=argument,
                                    declared_reference=binding.declared_reference,
                                )
                            )

            run_returns[run_var] = {
                name: self._local_binding(
                    reference,
                    parameter_bindings=parameter_bindings,
                    local_outputs=local_outputs,
                )
                for name, reference in flow_body.get("returns", {}).items()
            }

        main_returns = {
            name: self._main_binding(reference, run_returns)
            for name, reference in dsl_ast["main"].get("returns", {}).items()
        }
        for edge in edges:
            if nodes[edge.producer_node].operator_name == "format_output_values":
                raise ValueError("format_output_values is presentation-only; its output cannot feed another operator")
        return ExecutionGraph(
            analysis_name=str(dsl_ast["name"]),
            nodes=nodes,
            edges=edges,
            run_returns=run_returns,
            run_to_flow=run_to_flow,
            run_order=run_order,
            main_returns=main_returns,
        )

    @staticmethod
    def _literal(value: Any) -> ArtifactBinding:
        return ArtifactBinding(kind="literal", literal=value)

    def _main_binding(
        self,
        value: Any,
        run_returns: Mapping[str, Mapping[str, ArtifactBinding]],
    ) -> ArtifactBinding:
        if isinstance(value, LiteralString) or not isinstance(value, str) or "." not in value:
            return self._literal(value)
        root, field = value.split(".", 1)
        if root == "contract":
            return ArtifactBinding(
                kind="contract",
                declared_reference=value,
                contract_name=field,
                output_port=field,
            )
        if root in run_returns and field in run_returns[root]:
            binding = run_returns[root][field]
            return ArtifactBinding(
                kind=binding.kind,
                declared_reference=value,
                producer_node=binding.producer_node,
                output_port=binding.output_port,
                contract_name=binding.contract_name,
                literal=binding.literal,
            )
        return self._literal(value)

    def _local_binding(
        self,
        value: Any,
        *,
        parameter_bindings: Mapping[str, ArtifactBinding],
        local_outputs: Mapping[str, str],
    ) -> ArtifactBinding:
        if isinstance(value, LiteralString) or not isinstance(value, str):
            return self._literal(value)
        if value in parameter_bindings:
            return parameter_bindings[value]
        if "." in value:
            root, port = value.split(".", 1)
            if root in local_outputs:
                return ArtifactBinding(
                    kind="node_output",
                    declared_reference=value,
                    producer_node=local_outputs[root],
                    output_port=port,
                )
        return self._literal(value)

    def _expected_states(
        self,
        flow_name: str,
        flow_body: Mapping[str, Any],
    ) -> dict[tuple[int, str], dict[str, Any]]:
        global_subtasks = list(self.planning_trace.get("global_plan", {}).get("subtasks", ()))
        subtask_id = next(
            (
                str(item.get("id"))
                for item in global_subtasks
                if str(item.get("flow")) == flow_name
            ),
            "",
        )
        local = dict(self.planning_trace.get("local_flows", {}).get(subtask_id, {}))
        selected = list(local.get("selected_operators", ()))
        result: dict[tuple[int, str], dict[str, Any]] = {}
        cursor = 0
        for local_index, op_data in enumerate(flow_body.get("ops", ()), 1):
            operator_name = str(op_data.get("name") or "")
            while cursor < len(selected):
                candidate = dict(selected[cursor])
                cursor += 1
                if str(candidate.get("op") or candidate.get("operator_name") or "") != operator_name:
                    continue
                result[(local_index, operator_name)] = dict(
                    candidate.get("output_artifact_state", {})
                )
                break
        return result
