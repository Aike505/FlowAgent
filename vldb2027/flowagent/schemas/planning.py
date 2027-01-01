from __future__ import annotations

import dataclasses
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping


class PlanningSchemaError(ValueError):
    """Raised when an internal FlowAgent planning object is inconsistent."""


@dataclass(frozen=True)
class SourceRootNode:
    """Planning-only root for one declared table artifact.

    Source roots are visible in the planning IR and trace, but are compiled away
    to a Flow parameter/main binding.  ``load_table`` remains only a legacy
    local-planning alias and is never counted as a recalled analytical operator.
    """

    name: str
    contract_reference: str
    runtime_parameter: str
    aliases: tuple[str, ...] = ("io_table", "load_table")
    compiled_away: bool = True

    def __post_init__(self) -> None:
        if not self.name or not self.contract_reference.startswith("contract."):
            raise PlanningSchemaError(
                "SourceRootNode requires a name and contract.<artifact> reference"
            )
        if not self.runtime_parameter:
            raise PlanningSchemaError("SourceRootNode.runtime_parameter must not be empty")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FlowOutputBinding:
    """Bind a stable Flow artifact name to an exact operator output port."""

    name: str
    operator_port: str

    def __post_init__(self) -> None:
        if not self.name or not self.operator_port or "." not in self.operator_port:
            raise PlanningSchemaError(
                "FlowOutputBinding requires a name and an explicit '<var>.<port>'"
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AnswerBinding:
    """Deterministically select one answer value from a Flow output artifact."""

    answer_name: str
    flow_output: str
    field: str = ""
    row_selector: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    cast: str = ""
    formatting: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    cardinality: str = "scalar"
    on_missing: str = "error"
    on_multiple: str = "error"

    def __post_init__(self) -> None:
        if not self.answer_name or not self.flow_output:
            raise PlanningSchemaError(
                "AnswerBinding requires answer_name and flow_output"
            )
        if self.cardinality not in {"scalar", "list", "records"}:
            raise PlanningSchemaError(
                "AnswerBinding.cardinality must be scalar, list, or records"
            )
        if self.on_missing != "error" or self.on_multiple != "error":
            raise PlanningSchemaError(
                "AnswerBinding requires deterministic error policies"
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PartialTraceCheckpoint:
    """Append-only description of a durable planning checkpoint."""

    sequence: int
    stage: str
    status: str
    payload: Mapping[str, Any] = dataclasses.field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.sequence < 1 or not self.stage:
            raise PlanningSchemaError(
                "PartialTraceCheckpoint requires a positive sequence and stage"
            )
        if self.status not in {"started", "completed", "error"}:
            raise PlanningSchemaError(
                "PartialTraceCheckpoint.status must be started, completed, or error"
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RequirementSpec:
    """One normalized analytical requirement from the request contract."""

    id: str
    description: str
    deliverable: str = ""
    required: bool = True
    constraints: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.id or not self.description.strip():
            raise PlanningSchemaError("RequirementSpec requires id and description")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ArtifactSpec:
    """Minimal named artifact interface shared by global and local planning."""

    name: str
    kind: str = "table"
    required_fields: tuple[str, ...] = ()
    available_fields: tuple[str, ...] = ()
    grain: tuple[str, ...] = ()
    keys: tuple[str, ...] = ()
    description: str = ""

    def __post_init__(self) -> None:
        if not self.name:
            raise PlanningSchemaError("ArtifactSpec.name must not be empty")
        for label, values in (
            ("required_fields", self.required_fields),
            ("available_fields", self.available_fields),
            ("grain", self.grain),
            ("keys", self.keys),
        ):
            if len(set(values)) != len(values):
                raise PlanningSchemaError(
                    f"ArtifactSpec {self.name} contains duplicate {label}"
                )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CapabilityNode:
    """Retrieval-sized semantic capability inside one local Flow."""

    id: str
    goal: str
    category: str = ""
    category_hints: tuple[str, ...] = ()
    dependencies: tuple[str, ...] = ()
    input_artifacts: tuple[str, ...] = ()
    expected_output: str = ""
    required_fields: tuple[str, ...] = ()
    produced_fields: tuple[str, ...] = ()
    status: str = "planned"

    def __post_init__(self) -> None:
        hints = tuple(dict.fromkeys(self.category_hints))
        if not hints and self.category:
            hints = (self.category,)
        if not self.category and hints:
            object.__setattr__(self, "category", hints[0])
        object.__setattr__(self, "category_hints", hints)
        if not self.id or not self.goal.strip() or not hints:
            raise PlanningSchemaError(
                "CapabilityNode requires id, goal, and at least one category hint"
            )
        if self.id in self.dependencies:
            raise PlanningSchemaError(f"CapabilityNode {self.id} cannot depend on itself")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ArtifactState:
    """Declared, predicted, or observed state of one local artifact."""

    # 字段、粒度和来源用于规划及校验；state_source 标明证据来自声明、预测、样本还是实际运行。
    name: str
    kind: str = "table"
    available_fields: tuple[str, ...] = ()
    dtypes: Mapping[str, str] = field(default_factory=dict)
    grain: tuple[str, ...] = ()
    keys: tuple[str, ...] = ()
    filters: tuple[str, ...] = ()
    ordering: tuple[str, ...] = ()
    provenance: tuple[str, ...] = ()
    state_source: str = "declared"
    observation_scope: str = "contract"
    runtime_ref: str = ""

    def __post_init__(self) -> None:
        if not self.name:
            raise PlanningSchemaError("ArtifactState.name must not be empty")
        allowed_sources = {
            "declared",
            "predicted",
            "sample_observed",
            "runtime_observed",
        }
        if self.state_source not in allowed_sources:
            raise PlanningSchemaError(
                f"ArtifactState.state_source must be one of {sorted(allowed_sources)}"
            )

    def missing_fields(self, requirement: ArtifactSpec) -> tuple[str, ...]:
        available = set(self.available_fields)
        return tuple(
            field_name
            for field_name in requirement.required_fields
            if field_name not in available
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GroundingResult:
    """Auditable result of retrieval, state matching, and parameter grounding."""

    capability_id: str
    candidates: tuple[str, ...] = ()
    selected_operator: str | None = None
    parameters: Mapping[str, Any] = field(default_factory=dict)
    selection_reason: str = ""
    selection_reason_source: str = ""
    parameter_reason: Mapping[str, str] = field(default_factory=dict)
    rejection_reasons: Mapping[str, str] = field(default_factory=dict)
    status: str = "no_match"
    diagnostic: str = ""

    def __post_init__(self) -> None:
        if not self.capability_id:
            raise PlanningSchemaError("GroundingResult.capability_id must not be empty")
        if self.status not in {"selected", "no_match"}:
            raise PlanningSchemaError("GroundingResult.status must be selected or no_match")
        if self.status == "selected" and not self.selected_operator:
            raise PlanningSchemaError("selected GroundingResult requires selected_operator")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CapabilityGap:
    """Residual capability that survived direct grounding and one refinement."""

    capability_id: str
    goal: str
    inputs: tuple[str, ...] = ()
    expected_output: str = ""
    reason: str = "true_capability_gap"
    refinement_applied: bool = False
    registry_audit: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.capability_id or not self.goal.strip():
            raise PlanningSchemaError("CapabilityGap requires capability_id and goal")
        if self.reason not in {
            "retrieval_miss",
            "grounding_failure",
            "true_capability_gap",
        }:
            raise PlanningSchemaError(f"Unsupported capability gap reason: {self.reason}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DynamicOperatorCard:
    """Card-first contract for one run-local dynamically completed capability."""

    name: str
    description: str
    parameters: tuple[Mapping[str, Any], ...] = ()
    required_fields: tuple[str, ...] = ()
    produced_fields: tuple[str, ...] = ()
    constraints: tuple[str, ...] = ()
    category: str = "statistical_analysis"
    input_type: str = "dataframe"
    output_type: str = "dataframe"
    source: str = "dynamic"
    scope: str = "run_local"
    version: str = "1.3"
    input_ports: tuple[Mapping[str, Any], ...] = ()
    output_ports: tuple[Mapping[str, Any], ...] = (
        {
            "name": "out_1",
            "data_type": "pd.DataFrame",
            "description": "Run-local dynamic operator result.",
        },
    )
    implementation_signature: str = ""

    def __post_init__(self) -> None:
        if not self.name or not self.description.strip():
            raise PlanningSchemaError("DynamicOperatorCard requires name and description")
        if self.source != "dynamic" or self.scope != "run_local":
            raise PlanningSchemaError(
                "Dynamic operators must use source=dynamic and scope=run_local"
            )
        if not self.input_ports:
            object.__setattr__(
                self,
                "input_ports",
                ({"name": "df", "data_type": "pd.DataFrame", "required": True},),
            )
        input_names = [str(item.get("name") or "") for item in self.input_ports]
        output_names = [str(item.get("name") or "") for item in self.output_ports]
        if not all(input_names) or len(set(input_names)) != len(input_names):
            raise PlanningSchemaError("DynamicOperatorCard input ports must be unique")
        if not all(output_names) or len(set(output_names)) != len(output_names):
            raise PlanningSchemaError("DynamicOperatorCard output ports must be unique")

    def to_operator_card(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "category": self.category,
            "physical_category": "run_local_dynamic",
            "physical_operator": self.name,
            "card_version": self.version,
            "input_type": self.input_type,
            "output_type": self.output_type,
            "stage_role": "both",
            "description": self.description,
            "parameters": [dict(item) for item in self.parameters],
            "parameter_schema": [dict(item) for item in self.parameters],
            "input_ports": [dict(item) for item in self.input_ports],
            "returns": {
                "output_ports": [
                    {
                        "portId": str(item["name"]),
                        "dataType": str(item.get("data_type") or "pd.DataFrame"),
                        "description": str(item.get("description") or ""),
                    }
                    for item in self.output_ports
                ]
            },
            "requirements": [],
            "statistical_assumptions": [],
            "tags": ["dynamic", "run_local"],
            "required_fields": list(self.required_fields),
            "produced_fields": list(self.produced_fields),
            "constraints": list(self.constraints),
            "source": self.source,
            "scope": self.scope,
            "implementation_signature": self.implementation_signature,
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ArtifactHandle:
    """输入表的位置；逻辑名称由外层映射键提供。"""

    source_ref: str
    kind: str = "raw_table"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class LocalWorkspace:
    """Private planning state for exactly one 4.1 subtask."""

    subtask_id: str
    task_state: dict[str, Any] = field(default_factory=dict)
    handles: dict[str, ArtifactHandle] = field(default_factory=dict)
    declared_states: dict[str, ArtifactState] = field(default_factory=dict)
    predicted_states: dict[str, ArtifactState] = field(default_factory=dict)
    sample_observed_states: dict[str, ArtifactState] = field(default_factory=dict)
    runtime_observed_states: dict[str, ArtifactState] = field(default_factory=dict)
    refinement_used: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AnalysisContract:
    """User requirements, independent of tables and execution metadata."""

    requirements: tuple[RequirementSpec, ...] = ()

    def __post_init__(self) -> None:
        requirement_ids = [item.id for item in self.requirements]
        if len(set(requirement_ids)) != len(requirement_ids):
            raise PlanningSchemaError("AnalysisContract requirement ids must be unique")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ContractGenerationResult:
    contract: AnalysisContract
    status: str


@dataclass(frozen=True)
class PlanningContext:
    question: str
    tables: tuple[Mapping[str, Any], ...] = ()
    table_summary: str = ""
    auxiliary_resources: tuple[str, ...] = ()
    declared_resources: tuple[str, ...] | None = None
    output_resources: tuple[str, ...] = ()
    grounding_instruction: str = ""
    data_quality_insights: tuple[Mapping[str, Any], ...] = ()
    output_rules: Mapping[str, Any] = field(default_factory=dict)

    def resource_context(self) -> dict[str, Any]:
        names = [str(table["name"]) for table in self.tables]
        return {
            "tables": names,
            "declared_resources": (list(self.declared_resources) if self.declared_resources is not None
                                   else names + list(self.auxiliary_resources)),
            "contract_resources": names + list(self.auxiliary_resources),
            "resource_grounding_instruction": self.grounding_instruction or self.question,
            "output_resources": list(self.output_resources),
            "input_artifacts": {
                str(table["name"]): {"name": table["name"], "kind": "table",
                                      "available_fields": list(table.get("columns", ())),
                                      "grain": list(table.get("grain", ()))}
                for table in self.tables
            },
            "data_quality_insights": list(self.data_quality_insights),
        }


@dataclass(frozen=True)
class PlanningRequest:
    """Internal view joining a requirement contract with planning inputs."""

    contract: AnalysisContract
    context: PlanningContext
    resource_grounding: Mapping[str, Any] = field(default_factory=dict)

    @property
    def requirements(self):
        return self.contract.requirements

    @property
    def instruction(self):
        return self.context.question

    @property
    def data_context(self):
        return self.context.resource_context()

    @property
    def output_rules(self):
        return self.context.output_rules

    def to_dict(self):
        return self.contract.to_dict()


@dataclass(frozen=True)
class CompletionCondition:
    """Minimal machine-checkable completion contract for one local Flow."""

    required_outputs: tuple[str, ...]
    non_empty: tuple[str, ...] = ()
    required_fields: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    result_type: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.required_outputs:
            raise PlanningSchemaError("CompletionCondition.required_outputs must not be empty")
        if len(set(self.required_outputs)) != len(self.required_outputs):
            raise PlanningSchemaError("CompletionCondition.required_outputs must be unique")
        unknown = set(self.non_empty) - set(self.required_outputs)
        if unknown:
            raise PlanningSchemaError(
                f"CompletionCondition.non_empty references unknown outputs: {sorted(unknown)}"
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SubtaskSpec:
    """Global-plan interface for a single independently planned local Flow."""

    # inputs 的值是 contract.<输入> 或 <上游子任务>.<输出>，而不是表格数据本身。
    id: str
    flow: str
    goal: str
    inputs: Mapping[str, str]
    outputs: tuple[str, ...]
    completion_condition: CompletionCondition
    input_artifacts: Mapping[str, ArtifactSpec] = field(default_factory=dict)
    output_artifacts: Mapping[str, ArtifactSpec] = field(default_factory=dict)
    covers: tuple[str, ...] = ()
    answer_bindings: Mapping[str, AnswerBinding] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.id or not self.flow or not self.goal.strip():
            raise PlanningSchemaError("SubtaskSpec requires id, flow, and goal")
        if len(set(self.inputs)) != len(self.inputs):
            raise PlanningSchemaError(f"Subtask {self.id} contains duplicate input names")
        if tuple(self.outputs) != tuple(self.completion_condition.required_outputs):
            raise PlanningSchemaError(
                f"Subtask {self.id} outputs must equal completion required_outputs"
            )
        unknown_inputs = set(self.input_artifacts) - set(self.inputs)
        if unknown_inputs:
            raise PlanningSchemaError(
                f"Subtask {self.id} input_artifacts reference unknown inputs: "
                f"{sorted(unknown_inputs)}"
            )
        unknown_outputs = set(self.output_artifacts) - set(self.outputs)
        if unknown_outputs:
            raise PlanningSchemaError(
                f"Subtask {self.id} output_artifacts reference unknown outputs: "
                f"{sorted(unknown_outputs)}"
            )
        for name, spec in self.input_artifacts.items():
            if spec.name != name:
                raise PlanningSchemaError(
                    f"Subtask {self.id} input artifact key/name mismatch: {name}/{spec.name}"
                )
        for name, spec in self.output_artifacts.items():
            if spec.name != name:
                raise PlanningSchemaError(
                    f"Subtask {self.id} output artifact key/name mismatch: {name}/{spec.name}"
                )
        for name, binding in self.answer_bindings.items():
            if binding.answer_name != name or binding.flow_output not in self.outputs:
                raise PlanningSchemaError(
                    f"Subtask {self.id} invalid AnswerBinding for {name}"
                )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id, "flow": self.flow, "goal": self.goal,
            "inputs": dict(self.inputs),
            "input_fields": {name: list(self.input_artifacts[name].required_fields)
                             if name in self.input_artifacts else [] for name in self.inputs},
            "input_artifacts": {name: {"kind": spec.kind, "required_fields": list(spec.required_fields)}
                                for name, spec in self.input_artifacts.items() if spec.kind != 'table'},
            "outputs": {
                name: {"fields": list(dict.fromkeys(
                           (*self.completion_condition.required_fields.get(name, ()),
                            *(self.output_artifacts[name].available_fields if name in self.output_artifacts else ())))),
                       "grain": list(self.output_artifacts[name].grain) if name in self.output_artifacts else [],
                       **({"kind": self.output_artifacts[name].kind} if name in self.output_artifacts
                          and self.output_artifacts[name].kind != 'table' else {})}
                for name in self.outputs
            },
            "non_empty": list(self.completion_condition.non_empty),
            "covers": list(self.covers),
            "answer_bindings": {name: {"output": binding.flow_output, "field": binding.field,
                                       "row_selector": dict(binding.row_selector)}
                                for name, binding in self.answer_bindings.items()},
        }


@dataclass(frozen=True)
class DependencyEdge:
    """A named data-product edge such as S1.sales_data -> S2.df."""

    source: str
    target: str

    def __post_init__(self) -> None:
        if "." not in self.source or "." not in self.target:
            raise PlanningSchemaError(
                "DependencyEdge endpoints must use '<subtask>.<field>' notation"
            )

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass(frozen=True)
class GlobalPlan:
    """The sole source of truth for Flow-level scheduling in V1.1."""

    subtasks: tuple[SubtaskSpec, ...]
    dependencies: tuple[DependencyEdge, ...] = ()
    # 面向最终回答的子任务；内部数据依赖仍可使用其他子任务的输出。
    output_subtasks: tuple[str, ...] = ()
    # 具名 Flow 输出，例如 S2.correlation_result；不指向局部算子端口。
    output_tables: tuple[str, ...] = ()
    output_selection_source: str = "unspecified"
    proposed_output_subtasks: tuple[str, ...] = ()
    proposed_output_tables: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.subtasks:
            raise PlanningSchemaError("GlobalPlan requires at least one subtask")
        ids = [subtask.id for subtask in self.subtasks]
        flows = [subtask.flow for subtask in self.subtasks]
        if len(set(ids)) != len(ids):
            raise PlanningSchemaError("GlobalPlan subtask ids must be unique")
        if len(set(flows)) != len(flows):
            raise PlanningSchemaError("GlobalPlan flow names must be unique")
        if len(set(self.output_subtasks)) != len(self.output_subtasks) or set(self.output_subtasks) - set(ids):
            raise PlanningSchemaError("GlobalPlan output_subtasks must contain unique existing subtask IDs")
        valid_tables = {f"{item.id}.{name}" for item in self.subtasks for name in item.outputs
                        if item.id in self.output_subtasks}
        if len(set(self.output_tables)) != len(self.output_tables) or set(self.output_tables) - valid_tables:
            raise PlanningSchemaError("GlobalPlan output_tables must reference unique declared outputs of selected subtasks")
        if self.output_tables and {ref.split('.', 1)[0] for ref in self.output_tables} != set(self.output_subtasks):
            raise PlanningSchemaError("Every selected output subtask must contribute a table")
        self._validate_references()

    def _validate_references(self) -> None:
        by_id = {subtask.id: subtask for subtask in self.subtasks}
        for subtask in self.subtasks:
            for parameter, reference in subtask.inputs.items():
                if reference.startswith("contract."):
                    continue
                if "." not in reference:
                    raise PlanningSchemaError(
                        f"Subtask {subtask.id} input {parameter} has invalid reference: {reference}"
                    )
                source_id, field_name = reference.split(".", 1)
                if source_id not in by_id:
                    raise PlanningSchemaError(
                        f"Subtask {subtask.id} input {parameter} references unknown subtask {source_id}"
                    )
                if field_name not in by_id[source_id].outputs:
                    raise PlanningSchemaError(
                        f"Subtask {subtask.id} input {parameter} references unknown output "
                        f"{reference}"
                    )

        declared_edges = {(edge.source, edge.target) for edge in self.dependencies}
        inferred_edges = {
            (reference, f"{subtask.id}.{parameter}")
            for subtask in self.subtasks
            for parameter, reference in subtask.inputs.items()
            if not reference.startswith("contract.")
        }
        if declared_edges and declared_edges != inferred_edges:
            missing = inferred_edges - declared_edges
            extra = declared_edges - inferred_edges
            raise PlanningSchemaError(
                f"GlobalPlan dependencies disagree with input bindings; "
                f"missing={sorted(missing)}, extra={sorted(extra)}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {"subtasks": [subtask.to_dict() for subtask in self.subtasks],
                "output_tables": list(self.output_tables)}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> GlobalPlan:
        """Rebuild execution interfaces from the compact planning contract."""
        subtasks = []
        answer_names = set()
        for item in value["subtasks"]:
            inputs = dict(item["inputs"])
            output_specs = item["outputs"]
            outputs = tuple(output_specs)
            input_fields = item["input_fields"]
            bindings = {}
            for name, raw in item["answer_bindings"].items():
                selector = raw["row_selector"]
                if name in answer_names:
                    raise PlanningSchemaError(f"Duplicate answer binding: {name}")
                if any(isinstance(v, (Mapping, list, tuple)) for v in selector.values()):
                    raise PlanningSchemaError(f"AnswerBinding {name} supports scalar equality selectors only")
                answer_names.add(name)
                bindings[name] = AnswerBinding(name, raw["output"], raw["field"], selector)
            subtasks.append(SubtaskSpec(
                id=item["id"], flow=item["flow"], goal=item["goal"], inputs=inputs, outputs=outputs,
                completion_condition=CompletionCondition(
                    required_outputs=outputs, non_empty=tuple(item["non_empty"]),
                    required_fields={name: tuple(spec["fields"]) for name, spec in output_specs.items()}),
                input_artifacts={name: ArtifactSpec(name=name, kind=item.get('input_artifacts', {}).get(name, {}).get('kind', 'table'),
                                                    required_fields=tuple(input_fields[name]))
                                 for name in inputs},
                output_artifacts={name: ArtifactSpec(name=name, kind=spec.get('kind', 'table'), available_fields=tuple(spec["fields"]),
                                                    grain=tuple(spec["grain"]))
                                  for name, spec in output_specs.items()},
                covers=tuple(item["covers"]), answer_bindings=bindings,
            ))
        edges = tuple(DependencyEdge(reference, f"{task.id}.{parameter}")
                      for task in subtasks for parameter, reference in task.inputs.items()
                      if not reference.startswith("contract."))
        tables = tuple(value["output_tables"])
        selected = tuple(dict.fromkeys(ref.split(".", 1)[0] for ref in tables))
        return cls(tuple(subtasks), edges, selected, tables)
