from __future__ import annotations

import json

import pandas as pd
import pytest

from flowagent.core.operator_retrieval.input_binder import InputBinder
from flowagent.core.task_planning.global_subtask_planner import GlobalSubtaskPlanner
from flowagent.core.task_planning.local_task_planner import LocalTaskPlanner as Planner
from flowagent.core.execution.validator import DSLValidator
from experiments.baselines.flowagent.adapter import (
    _render_bound_answer_template,
    _resolve_answer_bindings,
)
from flowagent.library.library_loader_local import OperatorContractError, validate_operator_contract
from flowagent.schemas.planning import (
    AnswerBinding,
    ArtifactSpec,
    CompletionCondition,
    SubtaskSpec,
)


def _identity(df: pd.DataFrame):
    return {"out_1": df.copy()}


def _identity_operator():
    return {
        "identity": {
            "card": {
                "name": "identity",
                "category": "table_query",
                "input_type": "dataframe",
                "input_ports": [
                    {"name": "df", "data_type": "pd.DataFrame", "required": True}
                ],
                "parameter_schema": [],
                "parameters": [],
                "returns": {
                    "output_ports": [{"portId": "out_1", "dataType": "pd.DataFrame"}]
                },
            },
            "function": _identity,
        }
    }


def test_source_root_is_planning_only_and_compiled_away() -> None:
    artifacts = {"table": ArtifactSpec(name="table")}
    root = InputBinder.build_source_roots(artifacts)["table"]

    assert root.contract_reference == "contract.table"
    assert root.compiled_away is True
    assert root.aliases == ("io_table", "load_table")


def test_card_signature_mismatch_blocks_registration() -> None:
    card = {
        "input_type": "multi_dataframe",
        "input_ports": [{"name": "left"}, {"name": "missing_right"}],
        "parameter_schema": [],
        "returns": {"output_ports": [{"portId": "out_1"}]},
    }

    def implementation(left, right):
        return {"out_1": left}

    with pytest.raises(OperatorContractError, match="absent"):
        validate_operator_contract("broken", card, implementation)


def test_validator_rejects_unknown_parameters_and_unconsumed_flow_inputs() -> None:
    validator = DSLValidator(_identity_operator())
    with pytest.raises(ValueError, match="unknown parameter"):
        validator.validate_code(
            "analysis x { flow f(df) { t1 = op identity(df=df, invented=1) return {result: t1.out_1} } main { r1 = run f(df=contract.table) } }"
        )
    hierarchical = """
    analysis x {
      flow f(data, exclusions) {
        t1 = op identity(df=data)
        return {result: t1.out_1}
      }
      main { r1 = run f(data=contract.data, exclusions=contract.exclusions) }
    }
    """
    with pytest.raises(ValueError, match="unconsumed input parameters"):
        validator.validate_code(hierarchical)


def test_local_goal_does_not_expand_from_full_input_interface() -> None:
    subtask = SubtaskSpec(
        id="S1",
        flow="create_date",
        goal="Create Date from Year and Month",
        inputs={"source": "contract.sales"},
        input_artifacts={
            "source": ArtifactSpec(
                name="source",
                required_fields=("Year", "Month", "Dealership", "Sales"),
            )
        },
        outputs=("dated",),
        completion_condition=CompletionCondition(required_outputs=("dated",)),
    )
    instruction = (
        "Create Date from Year and Month using day 01.\n"
        "Aggregate Sales by Dealership and sort the final report."
    )

    enriched = Planner._enrich_local_goal(
        subtask, instruction, ["Create Date from Year and Month using day 01."]
    )

    assert "using day 01" in enriched
    assert "Aggregate Sales" not in enriched


def test_local_goal_prefers_requirement_details_over_broad_context() -> None:
    subtask = SubtaskSpec(
        id="S1",
        flow="create_date",
        goal=(
            "Create a Tableau-compatible Date from When Sold Year and "
            "When Sold Month as the first day formatted DD/MM/YYYY"
        ),
        inputs={"source": "contract.sales"},
        outputs=("dated",),
        covers=("R_DATE",),
        completion_condition=CompletionCondition(required_outputs=("dated",)),
    )
    instruction = (
        "## Context\n"
        "The goal is to create a date, calculate total sales, aggregate, and sort.\n"
        "## Requirements\n"
        "- Create a Tableau-compatible Date using When Sold Year and When Sold Month.\n"
        "- Construct it as the first day of the month.\n"
        "- Format the date as DD/MM/YYYY.\n"
        "- Calculate total sales per record.\n"
        "- Aggregate and sort by dealership.\n"
        "## Output\n- output.csv"
    )

    enriched = Planner._enrich_local_goal(
        subtask,
        instruction,
        {"R_DATE": (
            "Create a Tableau-compatible Date using When Sold Year and When Sold Month; "
            "construct it as the first day of the month and format it as DD/MM/YYYY."
        )},
    )

    assert "first day" in enriched
    assert "DD/MM/YYYY" in enriched
    assert "calculate total sales" not in enriched.lower()


def test_local_goal_does_not_retrieve_later_stage_with_same_columns() -> None:
    subtask = SubtaskSpec(
        id="S2",
        flow="add_total",
        goal="Calculate Total Cars Sold per record as Red Cars plus Blue Cars",
        inputs={"table": "S1.dated"},
        outputs=("totaled",),
        completion_condition=CompletionCondition(required_outputs=("totaled",)),
    )
    instruction = (
        "## Requirements\n"
        "- Calculate Total Cars Sold per record.\n"
        "- Total Cars Sold = Red Cars + Blue Cars.\n"
        "- Group by Date and Dealership, aggregating Total Cars Sold, Red Cars, and Blue Cars.\n"
        "## Output\n- output.csv"
    )

    enriched = Planner._enrich_local_goal(
        subtask,
        instruction,
        ["Total Cars Sold = Red Cars + Blue Cars."],
    )

    assert "Red Cars plus Blue Cars" in enriched
    assert "Group by Date" not in enriched


def test_local_sort_scope_does_not_reaggregate_or_reformat_date() -> None:
    subtask = SubtaskSpec(
        id="S4",
        flow="sort_output",
        goal=(
            "Sort the aggregated data by Date and Dealership and reorder columns "
            "to match the required output format"
        ),
        inputs={"table": "S3.summary"},
        outputs=("ordered",),
        covers=("R_ORDER",),
        completion_condition=CompletionCondition(required_outputs=("ordered",)),
    )
    instruction = (
        "## Requirements\n"
        "- Format the resulting Date as DD/MM/YYYY.\n"
        "- Group by Date and Dealership, summing Total Cars Sold.\n"
        "- Write rows ordered by Date and Dealership.\n"
        "## Output\n- output.csv"
    )

    enriched = Planner._enrich_local_goal(
        subtask, instruction, {"R_ORDER": "Write rows ordered by Date and Dealership."}
    )

    assert "Write rows ordered" in enriched
    assert "Group by Date" not in enriched
    assert "DD/MM/YYYY" not in enriched


def test_input_binder_rejects_ambiguous_multi_input_root() -> None:
    with pytest.raises(ValueError, match="Ambiguous multi-input capability root"):
        InputBinder.inject_load_roots(
            [
                {
                    "step_id": 1,
                    "intent": "Transform records",
                    "category": "data_transformation",
                    "dependencies": [],
                }
            ],
            {
                "left.csv": {"columns": ["left_id"]},
                "right.csv": {"columns": ["right_id"]},
            },
        )


def test_answer_binding_uses_key_selector_and_rejects_ambiguous_rows() -> None:
    result = {
        "stats": {
            "evidence": pd.DataFrame(
                {"target_column": ["x", "y"], "decision": ["Normal", "Not Normal"]}
            )
        }
    }
    trace = {
        "global_plan": {"subtasks": [{"id": "S1", "flow": "stats"}]},
        "local_flows": {
            "S1": {
                "answer_bindings": {
                    "dist_x": {
                        "flow_output": "evidence",
                        "field": "decision",
                        "row_selector": {"target_column": "x"},
                        "cast": "str",
                        "formatting": {},
                    }
                }
            }
        },
    }
    assert _resolve_answer_bindings(result, trace) == {"dist_x": "Normal"}

    trace["local_flows"]["S1"]["answer_bindings"]["dist_x"]["row_selector"] = {}
    with pytest.raises(ValueError, match="exactly one row"):
        _resolve_answer_bindings(result, trace)


def test_strict_answer_binding_rejects_implicit_runtime_alias() -> None:
    result = {"stats": {"evidence": pd.DataFrame({"mean": [1.5]})}}
    trace = {
        "global_plan": {"subtasks": [{"id": "S1", "flow": "stats"}]},
        "local_flows": {
            "S1": {
                "answer_bindings": {
                    "mean_value": {
                        "flow_output": "evidence",
                        "field": "mean_value",
                        "row_selector": {},
                        "cast": "float",
                        "formatting": {},
                    }
                }
            }
        },
    }

    assert _resolve_answer_bindings(result, trace) == {"mean_value": 1.5}
    with pytest.raises(KeyError, match="mean_value"):
        _resolve_answer_bindings(result, trace, strict_mode=True)


def test_partial_trace_payload_is_json_serializable() -> None:
    payload = {
        "sequence": 1,
        "stage": "global_plan",
        "status": "completed",
        "payload": {"subtasks": ["S1", "S2"]},
    }
    assert json.loads(json.dumps(payload))["payload"]["subtasks"] == ["S1", "S2"]


def test_global_plan_repairs_named_outlier_exclusion_dependency() -> None:
    upstream = SubtaskSpec(
        id="S1",
        flow="detect_outliers",
        goal="Detect Architecture outliers with Z-score",
        inputs={"table": "contract.table"},
        outputs=("outliers",),
        completion_condition=CompletionCondition(required_outputs=("outliers",)),
        output_artifacts={
            "outliers": ArtifactSpec(
                name="outliers",
                available_fields=("Year", "Architecture", "zscore"),
                grain=("Year",),
                keys=("Year",),
            )
        },
    )
    downstream = SubtaskSpec(
        id="S2",
        flow="summarize_without_outliers",
        goal="Calculate mean and std excluding identified outliers",
        inputs={"table": "contract.table"},
        outputs=("stats",),
        completion_condition=CompletionCondition(required_outputs=("stats",)),
    )
    repaired = GlobalSubtaskPlanner._repair_exclusion_dependencies(
        [upstream, downstream]
    )
    assert repaired[1].inputs["exclusions"] == "S1.outliers"
    assert repaired[1].input_artifacts["exclusions"].keys == ("Year",)
    assert "anti-join" in repaired[1].goal

    replaced_raw = SubtaskSpec(
        id="S2",
        flow="summarize_without_outliers",
        goal="Calculate mean and std excluding identified outliers",
        inputs={"table": "S1.outliers"},
        outputs=("stats",),
        completion_condition=CompletionCondition(required_outputs=("stats",)),
        input_artifacts={"table": ArtifactSpec(name="table", keys=("Year",))},
    )
    repaired = GlobalSubtaskPlanner._repair_exclusion_dependencies(
        [upstream, replaced_raw]
    )
    assert repaired[1].inputs == {
        "table": "contract.table",
        "exclusions": "S1.outliers",
    }
    assert repaired[1].completion_condition.required_fields == {
        "stats": ("mean", "std")
    }


def test_bound_answers_are_rendered_from_required_output_template() -> None:
    rendered = _render_bound_answer_template(
        "Required output format:\n@outlier_years[list]\n@mean_value[value]",
        {"outlier_years": [], "mean_value": 33.69},
    )

    assert rendered == "@outlier_years[[]]\n@mean_value[33.69]"
