from __future__ import annotations

from typing import Any, Mapping

import pandas as pd


class StrictConsistencyError(RuntimeError):
    """Raised when a strict FlowAgent run violates an internal interface gate."""


def _flow_result(
    execution_result: Mapping[str, Any],
    flow_name: str,
    single_flow: bool,
) -> Mapping[str, Any]:
    if single_flow:
        nested = execution_result.get(flow_name)
        if isinstance(nested, Mapping):
            return nested
        return execution_result
    value = execution_result.get(flow_name)
    return value if isinstance(value, Mapping) else {}


def _runtime_state(value: Any, runtime_ref: str) -> dict[str, Any]:
    if not isinstance(value, pd.DataFrame):
        return {
            "name": runtime_ref,
            "kind": type(value).__name__,
            "available_fields": [],
            "dtypes": {},
            "row_count": None,
            "state_source": "runtime_observed",
            "observation_scope": "full_runtime_output",
            "runtime_ref": runtime_ref,
        }
    return {
        "name": runtime_ref,
        "kind": "table",
        "available_fields": [str(value) for value in value.columns],
        "dtypes": {str(name): str(dtype) for name, dtype in value.dtypes.items()},
        "row_count": int(len(value)),
        "state_source": "runtime_observed",
        "observation_scope": "full_runtime_output",
        "runtime_ref": runtime_ref,
    }


def build_strict_gate(
    *,
    planner_trace: Mapping[str, Any],
    execution_result: Any,
    runtime_operators: Mapping[str, Any],
    hierarchical_trace: Mapping[str, Any],
    answer_resolution: list[dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate G1-G7 against the exact plan and runtime artifacts.

    G8 belongs to the frozen evaluator and is completed by
    ``python -m evaluation.diagnostics.strict_audit`` after predictions are finalized.
    """
    subtasks = list(planner_trace.get("global_plan", {}).get("subtasks", []))
    local_flows = planner_trace.get("local_flows", {})
    if not isinstance(local_flows, Mapping):
        local_flows = {}
    if not isinstance(execution_result, Mapping):
        execution_result = {}
    single_flow = len(subtasks) == 1

    signature_checks: list[dict[str, Any]] = []
    for subtask in subtasks:
        subtask_id = str(subtask.get("id") or "")
        local = local_flows.get(subtask_id, {})
        for selected in local.get("selected_operators", []):
            operator_name = str(selected.get("op") or "")
            card = dict(runtime_operators.get(operator_name, {}).get("card", {}))
            validation = dict(card.get("contract_validation", {}))
            passed = bool(card.get("implementation_signature")) and (
                validation.get("status") == "passed"
            )
            signature_checks.append(
                {
                    "subtask_id": subtask_id,
                    "operator": operator_name,
                    "implementation_signature": card.get(
                        "implementation_signature", ""
                    ),
                    "contract_validation": validation,
                    "status": "pass" if passed else "fail",
                }
            )

    schedule = {
        str(item.get("flow_name") or ""): item
        for item in hierarchical_trace.get("schedule", [])
    }
    run_var_by_subtask = {
        str(subtask.get("id") or ""): str(
            schedule.get(str(subtask.get("flow") or ""), {}).get("run_var") or ""
        )
        for subtask in subtasks
    }
    input_checks: list[dict[str, Any]] = []
    artifact_edges: list[dict[str, str]] = []
    for subtask in subtasks:
        subtask_id = str(subtask.get("id") or "")
        flow_name = str(subtask.get("flow") or "")
        declared_inputs = dict(subtask.get("inputs", {}))
        consumed = dict(schedule.get(flow_name, {}).get("input_references", {}))
        for parameter, reference in declared_inputs.items():
            actual = consumed.get(parameter)
            expected_runtime = str(reference)
            if not expected_runtime.startswith("contract.") and "." in expected_runtime:
                source_id, output_name = expected_runtime.split(".", 1)
                source_run_var = run_var_by_subtask.get(source_id, "")
                if source_run_var:
                    expected_runtime = f"{source_run_var}.{output_name}"
            passed = actual == expected_runtime
            input_checks.append(
                {
                    "subtask_id": subtask_id,
                    "flow": flow_name,
                    "parameter": parameter,
                    "declared_reference": reference,
                    "compiled_reference": expected_runtime,
                    "runtime_reference": actual,
                    "status": "pass" if passed else "fail",
                }
            )
            if passed:
                artifact_edges.append(
                    {
                        "source": str(reference),
                        "target": f"{subtask_id}.{parameter}",
                    }
                )

    output_checks: list[dict[str, Any]] = []
    state_schema_diff: list[dict[str, Any]] = []
    runtime_observed_states: dict[str, dict[str, Any]] = {}
    for subtask in subtasks:
        subtask_id = str(subtask.get("id") or "")
        flow_name = str(subtask.get("flow") or "")
        local = dict(local_flows.get(subtask_id, {}))
        current_result = _flow_result(execution_result, flow_name, single_flow)
        bindings = list(local.get("flow_output_bindings", []))
        terminal_state = {}
        selected = list(local.get("selected_operators", []))
        if selected:
            terminal_state = dict(selected[-1].get("output_artifact_state", {}))
        declared_specs = dict(subtask.get("output_artifacts", {}))
        runtime_observed_states[subtask_id] = {}
        for binding in bindings:
            output_name = str(binding.get("name") or "")
            operator_port = str(binding.get("operator_port") or "")
            runtime_value = current_result.get(output_name)
            runtime = _runtime_state(
                runtime_value, f"{flow_name}.{output_name}"
            )
            runtime_observed_states[subtask_id][output_name] = runtime
            bound = bool(output_name and "." in operator_port)
            reachable = output_name in current_result
            output_checks.append(
                {
                    "subtask_id": subtask_id,
                    "flow": flow_name,
                    "flow_output": output_name,
                    "operator_port": operator_port,
                    "runtime_reachable": reachable,
                    "status": "pass" if bound and reachable else "fail",
                }
            )
            predicted_fields = list(terminal_state.get("available_fields", []))
            runtime_fields = list(runtime.get("available_fields", []))
            declared_fields = list(
                dict(declared_specs.get(output_name, {})).get(
                    "available_fields", []
                )
            )
            exact_runtime_match = set(predicted_fields) == set(runtime_fields)
            answer_fields = [
                str(item.get("field") or "")
                for item in local.get("answer_bindings", {}).values()
                if str(item.get("flow_output") or "") == output_name
            ]
            explicit_binding_valid = all(
                field in runtime_fields for field in answer_fields if field
            )
            state_schema_diff.append(
                {
                    "subtask_id": subtask_id,
                    "flow": flow_name,
                    "flow_output": output_name,
                    "declared_fields": declared_fields,
                    "predicted_fields": predicted_fields,
                    "sample_observed_states": list(
                        dict(local.get("workspace", {}))
                        .get("sample_observed_states", {})
                        .values()
                    ),
                    "runtime_fields": runtime_fields,
                    "predicted_runtime_exact": exact_runtime_match,
                    "answer_binding_fields": answer_fields,
                    "explicit_answer_binding_valid": explicit_binding_valid,
                    "status": (
                        "pass"
                        if exact_runtime_match and explicit_binding_valid
                        else "fail"
                    ),
                }
            )

    binding_pass = bool(answer_resolution) and all(
        item.get("status") == "resolved"
        and item.get("field_resolution") == "exact"
        and not item.get("fallback_used", False)
        for item in answer_resolution
    )

    override_audit: list[dict[str, Any]] = []
    override_pass = True
    for subtask_id, local in local_flows.items():
        validation = str(local.get("validation") or "")
        traces = list(local.get("contract_override_trace", []))
        used = "override" in validation.lower()
        trace_valid = (not used) or all(
            item.get("rule_id")
            and item.get("reason")
            and item.get("before")
            and item.get("after")
            for item in traces
        )
        if used and not traces:
            trace_valid = False
        override_pass = override_pass and trace_valid
        override_audit.append(
            {
                "subtask_id": str(subtask_id),
                "override_used": used,
                "trace": traces,
                "status": "pass" if trace_valid else "fail",
            }
        )

    dynamic_checks: list[dict[str, Any]] = []
    registry = planner_trace.get("run_local_registry", {})
    if isinstance(registry, Mapping):
        for name, payload in registry.items():
            card = dict(payload.get("card", {}))
            parameters = {
                str(item.get("name") or "")
                for item in card.get("parameter_schema", card.get("parameters", []))
                if isinstance(item, Mapping)
            }
            passed = (
                card.get("source") == "dynamic"
                and card.get("scope") == "run_local"
                and not card.get("required_fields")
                and "target_columns" in parameters
                and bool(card.get("implementation_signature"))
            )
            dynamic_checks.append(
                {
                    "operator": str(name),
                    "required_fields": list(card.get("required_fields", [])),
                    "target_columns_parameterized": "target_columns" in parameters,
                    "implementation_signature": card.get(
                        "implementation_signature", ""
                    ),
                    "status": "pass" if passed else "fail",
                }
            )

    gates = {
        "G1": {
            "name": "card_signature_validation",
            "status": "pass"
            if signature_checks
            and all(item["status"] == "pass" for item in signature_checks)
            else "fail",
            "checks": signature_checks,
        },
        "G2": {
            "name": "input_consumption_status",
            "status": "pass"
            if input_checks
            and all(item["status"] == "pass" for item in input_checks)
            else "fail",
            "checks": input_checks,
            "artifact_edges": artifact_edges,
        },
        "G3": {
            "name": "flow_output_bindings",
            "status": "pass"
            if output_checks
            and all(item["status"] == "pass" for item in output_checks)
            else "fail",
            "checks": output_checks,
        },
        "G4": {
            "name": "state_schema_consistency",
            "status": "pass"
            if state_schema_diff
            and all(item["status"] == "pass" for item in state_schema_diff)
            else "fail",
            "checks": state_schema_diff,
        },
        "G5": {
            "name": "answer_binding_resolution",
            "status": "pass" if binding_pass else "fail",
            "checks": answer_resolution,
        },
        "G6": {
            "name": "contract_override_audit",
            "status": "pass" if override_pass else "fail",
            "checks": override_audit,
        },
        "G7": {
            "name": "dynamic_card_generalization",
            "status": "pass"
            if all(item["status"] == "pass" for item in dynamic_checks)
            else "fail",
            "checks": dynamic_checks,
            "not_applicable": not dynamic_checks,
        },
        "G8": {
            "name": "evaluator_ownership",
            "status": "pending",
            "reason": "Completed after immutable predictions are evaluated.",
        },
    }
    passed = all(gates[name]["status"] == "pass" for name in gates if name != "G8")
    return {
        "strict_schema_version": "1.0",
        "status": "pass" if passed else "fail",
        "gates": gates,
        "runtime_observed_states": runtime_observed_states,
        "state_schema_diff": state_schema_diff,
        "answer_binding_resolution": answer_resolution,
        "alias_resolution": [],
        "contract_override_audit": override_audit,
    }


def require_runtime_gates(report: Mapping[str, Any]) -> None:
    failures = [
        name
        for name, gate in dict(report.get("gates", {})).items()
        if name != "G8" and gate.get("status") != "pass"
    ]
    if failures:
        raise StrictConsistencyError(
            "Strict Internal Consistency Gate failed: " + ", ".join(failures)
        )
