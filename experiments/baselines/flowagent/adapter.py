from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import time
from contextlib import contextmanager
from pathlib import Path
from threading import Lock
from typing import Any, Mapping, Optional

import numpy as np
import pandas as pd

from experiments.runners.schemas import Artifact, ResultSpec, ResultStatus, TaskSpec
from experiments.baselines.base import Method, RunContext
from experiments.baselines.flowagent.strict import build_strict_gate, require_runtime_gates
from experiments.runners.dsl_failure_diagnostics import checkpoint_summary
from experiments.baselines.flowagent.materializer import (
    build_artifact_bindings,
    materialize_required_artifacts,
)


from flowagent.configuration import FlowAgentSettings

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def plan_workflow(global_planner, local_planner, user_query, csv_paths, input_names=None,
                  public_resource_names=None, required_output_names=None,
                  resource_grounding_instruction=None, *, output_dir=None, task_id="task"):
    """Plan with the same incremental selection used by the experiment entry."""
    from flowagent.core.dsl.generation import MainCompiler, generate_dsl
    from flowagent.core.dsl.validation import validate_dsl
    from flowagent.core.operator_retrieval.temporary_operator import load_temporary_operators

    prepared = global_planner.plan(user_query, csv_paths, input_names, public_resource_names,
                                   required_output_names, resource_grounding_instruction)
    if prepared is None:
        local_planner.last_planning_trace = global_planner.last_planning_trace
        clarification = global_planner.last_planning_trace.get('clarification')
        if clarification:
            local_planner.last_local_failure = {'status': 'needs_clarification', **clarification}
        return None
    folder = Path(output_dir or ".")
    study = local_planner.plan(prepared, folder, task_id)
    study.update(case_id=task_id, question=user_query)
    trace = prepared["trace"]
    trace["global_plan"] = study["global_plan"]
    trace["subtasks"] = study["subtasks"]
    trace["local_flows"] = {item["subtask_id"]: {
        "local_steps": item.get("capabilities", []),
        "selected_operators": item.get("selection", {}).get("steps", []),
        "answer_bindings": {name: {**binding, "flow_output": binding["output"]}
                            for name, binding in next(subtask for subtask in study["global_plan"]["subtasks"]
                                if subtask["id"] == item["subtask_id"]).get("answer_bindings", {}).items()},
    } for item in study["subtasks"]}
    local_planner.last_planning_trace = trace
    if study["status"] != "pass":
        local_planner.last_local_failure = (study["subtasks"][-1].get("selection")
                                            or study["subtasks"][-1].get("capability_planning", {}))
        return None
    adaptations = [{"name": step["operator"], **step["adaptation"]}
                   for item in study["subtasks"] for step in item["selection"]["steps"]
                   if step.get("adaptation")]
    local_planner.all_operators.update(load_temporary_operators(adaptations))
    generation = generate_dsl(study, study, None, folder)
    trace["dsl_generation"] = generation
    if generation["status"] != "pass":
        local_planner.last_local_failure = generation
        return None
    dsl = (folder / generation["dsl_file"]).read_text(encoding="utf-8")
    validation = validate_dsl(dsl, local_planner.all_operators, input_contract=set(input_names or ()),
                              case_id=task_id, dsl_file=generation["dsl_file"])
    trace["dsl_static_validation"] = validation
    (folder / f"{task_id}_validation.json").write_text(
        json.dumps(validation, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if validation["status"] != "pass":
        local_planner.last_local_failure = validation
        return None
    main = MainCompiler().compile(prepared["global_plan"])
    trace["main_compilation"] = {"subtask_to_flow": main["subtask_to_flow"],
                                 "subtask_to_run": main["subtask_to_run"]}
    trace["validation"] = "Passed"
    return {"dsl_code": dsl, "trace": trace, "study": study}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _serialize(value: Any) -> Any:
    if isinstance(value, pd.DataFrame):
        return value.where(pd.notnull(value), None).to_dict(orient="records")
    if isinstance(value, pd.Series):
        return value.where(pd.notnull(value), None).to_dict()
    if isinstance(value, dict):
        return {str(key): _serialize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_serialize(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _cast_bound_value(value: Any, cast: str) -> Any:
    normalized = str(cast or "").lower()
    if not normalized:
        return value
    if normalized in {"float", "number", "double"}:
        return float(value)
    if normalized in {"int", "integer"}:
        return int(value)
    if normalized in {"bool", "boolean"}:
        if isinstance(value, (bool, np.bool_)):
            return bool(value)
        if str(value).strip().lower() in {"true", "yes", "1"}:
            return True
        if str(value).strip().lower() in {"false", "no", "0"}:
            return False
        raise ValueError(f"Invalid boolean AnswerBinding value: {value!r}")
    if normalized in {"str", "string", "text"}:
        return str(value)
    if normalized in {"list", "array"}:
        return list(value) if isinstance(value, (list, tuple)) else [value]
    raise ValueError(f"Unsupported AnswerBinding cast: {cast}")


def _resolve_answer_bindings(
    execution_result: Any,
    planner_trace: dict[str, Any],
    *,
    strict_mode: bool = False,
    resolution_trace: list[dict[str, Any]] | None = None,
    apply_formatting: bool = True,
) -> dict[str, Any]:
    """Materialize typed AnswerBindings without positional row guessing."""
    global_subtasks = planner_trace.get("global_plan", {}).get("subtasks", [])
    local_flows = planner_trace.get("local_flows", {})
    if not isinstance(execution_result, dict):
        return {}
    single_flow = len(global_subtasks) == 1
    resolved: dict[str, Any] = {}

    def runtime_field(answer_name: str, declared: str, columns: Any) -> str:
        from flowagent.core.operator_cards.field_contracts import resolve_metric_field
        native = resolve_metric_field(declared, list(map(str, columns)))
        if native in columns:
            return native
        available = {str(value).lower(): str(value) for value in columns}
        if declared and declared.lower() in available:
            return available[declared.lower()]
        text = f"{answer_name} {declared}".lower()
        candidates: list[str] = []
        if "rmse" in text or "root_mean_squared_error" in text or "root mean square" in text:
            candidates += ["rmse", "root_mean_squared_error"]
        elif "mse" in text or "mean_squared_error" in text or "mean squared error" in text:
            candidates += ["mse", "mean_squared_error"]
        if "count" in text or "within" in text:
            candidates += ["count"]
        if "signific" in text:
            candidates += ["significance", "significant", "decision"]
        if "kurt" in text:
            candidates += ["kurtosis", "kurt"]
        if "skew" in text:
            candidates += ["skewness", "skew"]
        if any(alias in text for alias in ("std", "stdev", "standard_deviation", "standard deviation")):
            candidates += ["std", "stdev", "standard_deviation"]
        if "mean" in text:
            candidates += ["mean", "mean_value"]
        if "correlation" in text or "pearson" in text:
            candidates += ["correlation_coefficient", "correlation", "r"]
        if "dist" in text or "normal" in text:
            candidates += ["decision", "distribution", "is_normal"]
        if "year" in text:
            candidates += ["year"]
        for candidate in candidates:
            if candidate in available:
                return available[candidate]
        return declared
    for subtask in global_subtasks:
        subtask_id = str(subtask.get("id") or "")
        flow_name = str(subtask.get("flow") or "")
        local = local_flows.get(subtask_id, {})
        bindings = local.get("answer_bindings", {})
        if not isinstance(bindings, dict) or not bindings:
            continue
        # main 具名输出使用 Sx_<输出名>，旧 DSL 则仍可能返回 Flow 嵌套结果。
        named_result = {name: execution_result[f"{subtask_id}_{name}"]
                        for name in subtask.get("outputs", [])
                        if f"{subtask_id}_{name}" in execution_result}
        flow_result = named_result or (execution_result if single_flow else execution_result.get(flow_name))
        if (
            single_flow
            and flow_name in execution_result
            and isinstance(execution_result.get(flow_name), dict)
        ):
            flow_result = execution_result[flow_name]
        if not isinstance(flow_result, dict):
            raise ValueError(
                f"AnswerBinding cannot locate Flow result for {subtask_id}/{flow_name}"
            )
        for answer_name, binding in bindings.items():
            flow_output = str(binding.get("flow_output") or "")
            artifact = flow_result.get(flow_output)
            output_spec = subtask.get("outputs", {}).get(flow_output, {}) if isinstance(subtask.get("outputs"), dict) else {}
            if output_spec.get("kind") == "scalar":
                field = str(binding.get("field") or "")
                if (not isinstance(artifact, (str, bool, int, float, np.generic))
                        or binding.get("row_selector") or binding.get("cardinality", "scalar") != "scalar"
                        or (field and field not in output_spec.get("fields", ()))):
                    raise ValueError(f"AnswerBinding {answer_name} cannot bind scalar output {flow_output!r}")
                value = _cast_bound_value(artifact, str(binding.get("cast") or ""))
                if isinstance(value, np.generic):
                    value = value.item()
                formatting = binding.get("formatting") or {}
                if apply_formatting and formatting.get("decimals") is not None and isinstance(value, (int, float)) and not isinstance(value, bool):
                    value = round(value, int(formatting["decimals"]))
                resolved[str(answer_name)] = value
                if resolution_trace is not None:
                    resolution_trace.append({"subtask_id": subtask_id, "flow": flow_name,
                                             "answer_name": str(answer_name), "flow_output": flow_output,
                                             "field": field, "cardinality": "scalar",
                                             "fallback_used": False, "status": "resolved"})
                continue
            if not isinstance(artifact, pd.DataFrame):
                raise TypeError(
                    f"AnswerBinding {answer_name} requires DataFrame Flow output "
                    f"{flow_output!r}"
                )
            selected = artifact
            selector = binding.get("row_selector", {})
            if isinstance(selector, dict):
                for key, expected in selector.items():
                    if key not in selected.columns:
                        raise KeyError(
                            f"AnswerBinding {answer_name} selector field {key!r} is missing"
                        )
                    selected = selected[selected[key] == expected]
            declared_field = str(binding.get("field") or "")
            # Do not silently label p_value as is_normal (or another categorical
            # answer) when the actual semantic field is present in the table.
            from flowagent.core.answer.answer_evidence_contract import preferred_semantic_field
            preferred_field = preferred_semantic_field(
                str(answer_name), declared_field, list(selected.columns),
                strict_mode=strict_mode,
            )
            field_name = preferred_field or (
                declared_field
                if strict_mode
                else runtime_field(str(answer_name), declared_field, selected.columns)
            )
            cardinality = str(binding.get("cardinality") or "scalar").lower()
            if not field_name and cardinality != "records":
                if resolution_trace is not None:
                    resolution_trace.append(
                        {
                            "subtask_id": subtask_id,
                            "flow": flow_name,
                            "answer_name": str(answer_name),
                            "flow_output": flow_output,
                            "declared_field": declared_field,
                            "runtime_columns": [str(item) for item in artifact.columns],
                            "status": "skipped_table_binding",
                        }
                    )
                continue
            if field_name and field_name not in selected.columns:
                raise KeyError(
                    f"AnswerBinding {answer_name} field {field_name!r} is absent; "
                    f"available={list(selected.columns)}"
                )
            cast = str(binding.get("cast") or "")
            if cast.lower() in {"list", "array"} and cardinality == "scalar":
                cardinality = "list"

            if cardinality == "records":
                value: Any = selected.to_dict(orient="records")
            elif cardinality == "list":
                if not field_name:
                    raise ValueError(
                        f"AnswerBinding {answer_name} list cardinality requires a field"
                    )
                value = selected[field_name].tolist()
                value = _cast_bound_value(value, cast)
            else:
                if not field_name:
                    raise ValueError(
                        f"AnswerBinding {answer_name} scalar cardinality requires a field"
                    )
                if len(selected) != 1:
                    raise ValueError(
                        f"AnswerBinding {answer_name} expected exactly one row, got "
                        f"{len(selected)}"
                    )
                value = _cast_bound_value(selected.iloc[0][field_name], cast)

            formatting = binding.get("formatting", {})
            decimals = formatting.get("decimals") if isinstance(formatting, dict) else None
            if apply_formatting and decimals is not None:
                precision = int(decimals)

                def round_value(item: Any) -> Any:
                    if isinstance(item, dict):
                        return {key: round_value(child) for key, child in item.items()}
                    if isinstance(item, list):
                        return [round_value(child) for child in item]
                    if isinstance(item, bool) or item is None or isinstance(item, str):
                        return item
                    try:
                        return round(float(item), precision)
                    except (TypeError, ValueError):
                        return item

                value = round_value(value)
            resolved[str(answer_name)] = value
            if resolution_trace is not None:
                resolution_trace.append(
                    {
                        "subtask_id": subtask_id,
                        "flow": flow_name,
                        "answer_name": str(answer_name),
                        "flow_output": flow_output,
                        "field": field_name,
                        "declared_field": declared_field,
                        "field_resolution": (
                            "exact" if field_name == declared_field else "implicit_alias"
                        ),
                        "row_selector": dict(selector)
                        if isinstance(selector, dict)
                        else {},
                        "runtime_columns": [str(item) for item in artifact.columns],
                        "matched_rows": int(len(selected)),
                        "cardinality": cardinality,
                        "fallback_used": field_name != declared_field,
                        "status": "resolved",
                    }
                )
    return resolved


def _answer_key(value: str) -> str:
    """Normalize semantic answer names for deterministic output-name matching."""
    tokens = re.findall(r"[a-z0-9]+", str(value).lower().replace("_", " "))
    while tokens and tokens[-1] in {"value", "result", "answer"}:
        tokens.pop()
    return "".join(tokens)


def _render_bound_answer_template(
    instruction: str,
    bound_answers: dict[str, Any],
    output_names: tuple[str, ...] = (),
    presentation_trace: list[dict[str, Any]] | None = None,
    presentation_contract: str = "",
) -> str | None:
    """Render tagged scalar answers without asking an LLM to invent tag names."""
    names = [str(name) for name in output_names if str(name).strip()]
    if not names:
        names = list(
            dict.fromkeys(
                re.findall(r"@([A-Za-z_][A-Za-z0-9_]*)\[[^\]\r\n]*\]", instruction)
            )
        )
    if not names or not bound_answers:
        return None

    normalized = {str(key).lstrip("@"): value for key, value in bound_answers.items()}
    by_key: dict[str, list[Any]] = {}
    for key, value in normalized.items():
        by_key.setdefault(_answer_key(key), []).append(value)
    resolved: dict[str, Any] = {}

    for name in names:
        if name in normalized:
            resolved[name] = normalized[name]
            continue
        semantic_key = _answer_key(name)
        if semantic_key in by_key and len(by_key[semantic_key]) == 1:
            resolved[name] = by_key[semantic_key][0]

    # One declared output + one bound answer is unambiguous even if their
    # human-readable labels differ: mean_fare vs "mean fare value".
    if len(names) == 1 and len(normalized) == 1 and names[0] not in resolved:
        resolved[names[0]] = next(iter(normalized.values()))

    if any(name not in resolved for name in names):
        return None

    from flowagent.core.answer.output_presentation import present_answers
    resolved = present_answers(resolved, instruction + "\n" + presentation_contract, trace=presentation_trace)

    def render(value: Any) -> str:
        if isinstance(value, (dict, list, tuple)):
            normalized = list(value) if isinstance(value, tuple) else value
            return json.dumps(_serialize(normalized), ensure_ascii=False)
        if isinstance(value, bool):
            return "true" if value else "false"
        if value is None:
            return "null"
        return str(value)

    return "\n".join(f"@{name}[{render(resolved[name])}]" for name in names)


def _compact_category_plan(items: Any) -> list[dict[str, Any]]:
    if not isinstance(items, list):
        return []
    compact: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        row = {
            "step_id": item.get("step_id"),
            "intent": item.get("intent"),
            "category": item.get("category"),
            "dependencies": item.get("dependencies", []),
        }
        for key in ("required_fields", "produced_fields"):
            if item.get(key):
                row[key] = item[key]
        compact.append(row)
    return compact


def _compact_operator_plan(items: Any) -> Any:
    if isinstance(items, dict):
        # 多流程按子任务保存，不要将映射误当成空计划丢弃。
        return {str(key): _compact_operator_plan(value) for key, value in items.items()}
    if not isinstance(items, list):
        return []
    compact: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        row = {
            "step": item.get("step", item.get("step_id")),
            "operator": item.get("op", item.get("operator_name")),
            "dependencies": item.get("deps", item.get("dependencies", [])),
        }
        if item.get("grounded_parameters"):
            row["parameters"] = item["grounded_parameters"]
        if item.get("selection_reason"):
            row["selection_reason"] = item["selection_reason"]
            row["selection_reason_source"] = item.get("selection_reason_source", "")
        if item.get("parameter_reason"):
            row["parameter_reason"] = item["parameter_reason"]
            row["parameter_reason_source"] = item.get("parameter_reason_source", "")
        compact.append(row)
    return compact


def _compact_global_plan(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    subtasks = []
    for item in value.get("subtasks", []):
        if not isinstance(item, dict):
            continue
        subtasks.append(
            {
                "id": item.get("id"),
                "flow": item.get("flow"),
                "goal": item.get("goal"),
                "inputs": item.get("inputs", {}),
                "outputs": item.get("outputs", []),
            }
        )
    return {"subtasks": subtasks, **{key: value[key] for key in (
        "output_subtasks", "output_tables", "output_selection_source",
        "proposed_output_subtasks", "proposed_output_tables") if key in value}}


def _compact_contract(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    compact: dict[str, Any] = {}
    for key in (
        "instruction",
        "requirements",
        "output_rules",
    ):
        if value.get(key):
            compact[key] = value[key]

    grounding = value.get("resource_grounding")
    if isinstance(grounding, dict):
        compact["resource_grounding"] = {
            key: grounding.get(key)
            for key in ("status", "missing_resources", "ambiguous_resources")
            if key in grounding
        }
    return compact


def _compact_task_detail(payload: dict[str, Any]) -> dict[str, Any]:
    """Build the human-readable per-task detail written to details/<task>.json."""
    planner = payload.get("planner_trace", {})
    if not isinstance(planner, dict):
        planner = {}

    inputs = []
    for item in payload.get("inputs", []):
        if isinstance(item, dict):
            inputs.append(
                {
                    "name": item.get("logical_name"),
                    "role": item.get("planner_role"),
                }
            )

    planning_detail = {
        "contract": _compact_contract(planner.get("contract")),
        "global_plan": _compact_global_plan(planner.get("global_plan")),
        "category_plan": _compact_category_plan(planner.get("category_plan")),
        "operator_plan": _compact_operator_plan(planner.get("operator_plan")),
        "validation": planner.get("validation"),
        "checkpoints": checkpoint_summary(payload.get("planner_checkpoints")),

        "dsl_static_validation": planner.get("dsl_static_validation"),
        "failure_events": [item for item in payload.get("planner_checkpoints", [])
                           if item.get("status") == "error"],
    }
    failure = payload.get("planner_failure")
    if isinstance(failure, dict) and failure:
        planning_detail["failure"] = {
            "subtask_id": failure.get("subtask_id"),
            "validation": failure.get("validation"),
            "semantic_steps": _compact_category_plan(
                failure.get("semantic_steps", [])
            ),
            "selected_operators": _compact_operator_plan(
                failure.get("selected_operators", [])
            ),
            "feedback": list(failure.get("feedback_history", []))[-1:],
            "selection_failures": list(failure.get("selection_failures", [])),
            "grounding_results": list(failure.get("grounding_results", [])),
        }

    detail = {
        "run_record": payload.get("run_record"),
        "task_id": payload.get("task_id"),
        "status": payload.get("status"),
        "stage": payload.get("stage"),
        "inputs": inputs,
        "planning": planning_detail,
        "result": {
            "dsl_generated": bool(payload.get("dsl")),
            "execution_success": bool(payload.get("execution_success")),
            "complete_task_success": bool(payload.get("complete_task_success")),
            "answer_bindings": payload.get("answer_bindings_result", {}),
            "output_presentation": payload.get("output_presentation", []),
            "answer_binding_resolution": payload.get(
                "answer_binding_resolution", []
            ),
            "execution_result": payload.get("execution_result_summary", {}),
        },
    }
    detail["diagnostics"] = {
        "dynamic_completion_attempts": [
            {"status": str(item.get("status"))}
            for item in payload.get("dynamic_completion_attempts", [])
            if isinstance(item, dict)
        ],
    }
    if payload.get("error"):
        detail["result"]["error"] = payload["error"]
    for key in ("answer_extraction", "answer_binding_fallback", "run_local_registry"):
        if key in payload:
            detail["diagnostics"][key] = payload[key]
    return detail


def _apply_operator_policy(
    operators: dict[str, Any],
    allow_python_analysis: Any = False,
) -> dict[str, Any]:
    if not isinstance(allow_python_analysis, bool):
        raise ValueError("FlowAgent method_config.allow_python_analysis must be true or false")
    if allow_python_analysis:
        raise ValueError(
            "python_analysis is permanently disabled in the operator-based FlowAgent method"
        )
    selected = dict(operators)
    selected.pop("python_analysis", None)
    if not selected:
        raise RuntimeError("FlowAgent operator policy removed every operator")
    return selected


_fast_path_lock = Lock()
_fast_path_users = 0
_fast_path_previous: str | None = None


@contextmanager
def _temporary_fast_path(value: Any):
    """Compatibility guard: the formal FlowAgent method can never enable Fast Path."""
    global _fast_path_users, _fast_path_previous
    if value is None:
        value = False
    if not isinstance(value, bool):
        raise ValueError("FlowAgent method_config.fast_path must be true or false")
    if value:
        raise ValueError("FlowAgent Fast Path is permanently disabled")

    configured = "0"
    with _fast_path_lock:
        if _fast_path_users == 0:
            _fast_path_previous = os.environ.get("FA_FASTPATH")
            os.environ["FA_FASTPATH"] = configured
        _fast_path_users += 1
    try:
        yield configured
    finally:
        with _fast_path_lock:
            _fast_path_users -= 1
            if _fast_path_users == 0:
                if _fast_path_previous is None:
                    os.environ.pop("FA_FASTPATH", None)
                else:
                    os.environ["FA_FASTPATH"] = _fast_path_previous


class FlowAgentAdapter(Method):
    """Thin experiment adapter around the active FlowAgent implementation.

    Method configuration is loaded from ``flowagent/config.yaml``.
    ``config`` is reserved for explicit ablation overrides.
    """

    name = "flowagent"

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        super().__init__(config)
        self.settings = FlowAgentSettings.from_ablation(config)
        # 仅在指定消融或恢复旧实验时读取内部覆盖；日常设置来自 YAML。
        self.internal = self.settings.internal
        if self.settings.answer_mode == "table_summary_answer" and self.internal.get("strict_mode", False):
            raise ValueError("table_summary_answer is incompatible with strict binding gates")
        self.fault_injections = list(self.internal.get("fault_injections", []))

    def _invoke_flowagent(
        self,
        task: TaskSpec,
        csv_paths: list[str],
        tables: dict[str, pd.DataFrame],
        trace_payload: dict[str, Any],
        context: RunContext,
    ) -> tuple[Any, str, tuple[Artifact, ...]]:
        """Call the active FlowAgent implementation without duplicating its method body."""
        from flowagent.core.task_planning.global_task_planner import GlobalTaskPlanner
        from flowagent.core.task_planning.local_task_planner import LocalTaskPlanner
        from flowagent.core.execution.executor import DSLExecutor
        from flowagent.library.library_loader_local import load_library
        from flowagent.utils.llm_caller import ModelClient

        if self.internal.get("operator_registry_path"):
            _, _, all_operators = load_library(Path(self.internal["operator_registry_path"]))
        else:
            _, _, all_operators = load_library()
        allow_python_analysis = self.internal.get("allow_python_analysis", False)
        operators = _apply_operator_policy(all_operators, allow_python_analysis)
        trace_payload["operator_policy"] = {
            "allow_python_analysis": allow_python_analysis,
            "operator_count": len(operators),
        }
        if not operators:
            raise RuntimeError("FlowAgent operator library is empty")
        llm = ModelClient()
        from flowagent.core.trace.run_record import ACTIVE, digest
        if ACTIVE.get() is not None:
            from flowagent.library.library_loader_local import configured_registry
            registry = Path(self.internal["operator_registry_path"]) if self.internal.get(
                "operator_registry_path") else configured_registry()
            ACTIVE.get().update(model=getattr(getattr(llm, "llm_conf", None), "model", None),
                                registry=registry, registry_sha256=digest(registry),
                                policy=trace_payload["operator_policy"])
        dynamic_completion = self.settings.dynamic_completion
        if not isinstance(dynamic_completion, bool):
            raise ValueError("FlowAgent method_config.dynamic_completion must be true or false")
        strict_mode = self.internal.get("strict_mode", False)
        if not isinstance(strict_mode, bool):
            raise ValueError("FlowAgent method_config.strict_mode must be true or false")
        global_decomposition = self.settings.global_decomposition
        if not isinstance(global_decomposition, bool):
            raise ValueError(
                "FlowAgent method_config.global_decomposition must be true or false"
            )
        safe_id = "".join(
            char if char.isalnum() or char in "-_." else "_"
            for char in task.task_id
        )
        context.details_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_path = context.details_dir / f"{safe_id}.json"

        def persist_planner_checkpoint(checkpoint: dict[str, Any]) -> None:
            trace_payload.setdefault("planner_checkpoints", []).append(checkpoint)
            trace_payload["stage"] = checkpoint.get("stage", "planning")
            self._write_trace(checkpoint_path, trace_payload)

        global_planner = GlobalTaskPlanner(llm, checkpoint_callback=persist_planner_checkpoint,
                                           global_decomposition=global_decomposition)
        global_planner.dynamic_completion = dynamic_completion
        global_planner.strict_mode = strict_mode
        planner = LocalTaskPlanner(
            llm, operators, retrieval_mode=self.settings.retrieval_mode,
            retrieval_weights={"name": self.internal.get("name_retrieval_weight", 1.0),
                               "card": self.internal.get("card_retrieval_weight", 1.0)},
            retrieval_rank_constant=self.internal.get("retrieval_rank_constant", 60),
            state_mode=self.internal.get("state_mode", "predicted"),
        )
        planner.operator_selector.compact_binding = self.internal.get("compact_binding", False)
        planner.operator_selector.grammar_specialization = self.settings.grammar_specialization
        trace_payload["stage"] = "planning"
        planning_instruction = task.instruction
        if task.metadata.get("input_source") == "official_raw":
            # 答案格式可能包含指标、分组等语义，因此规划仍可见完整公开要求；
            # 仅把标签和小数展示留给最终回答，不能丢弃分析约束。
            planning_instruction = task.metadata["source_question"]
            if task.metadata.get("source_constraints"):
                planning_instruction += "\n\nConstraints:\n" + task.metadata["source_constraints"]
            planning_instruction += "\n\nAnswer format (also preserve its required answer semantics):\n" + task.metadata["source_format"]
        public_resource_context = str(
            trace_payload.pop("_public_resource_context", "") or ""
        )
        public_resource_names = list(
            trace_payload.pop("_public_resource_names", []) or []
        )
        if public_resource_context:
            planning_instruction += (
                "\n\n公开辅助任务资源（仅用于理解用户要求和公式，不得视为 Gold）：\n"
                + public_resource_context
            )
        if task.output_contract.type == "workspace_files":
            required = ", ".join(task.output_contract.required_artifacts)
            planning_instruction += (
                "\n\n公开输出契约：请按要求输出以下顺序的表格文件： "
                f"{required}。每个交付物必须对应唯一的终端命名表输出，"
                "并保持与要求一致的语义顺序。"
            )
        elif self.settings.answer_mode == "table_summary_answer":
            planning_instruction += (
                "\n\n执行目标：输出足以回答原始问题的聚焦结果表，保留必要列、分组和原始精度。"
                "最终答案文字、标签和小数显示由执行后的回答模块处理，"
                "不需要专门的答案格式算子或逐标签标量绑定。"
            )
        with _temporary_fast_path(self.internal.get("fast_path", False)) as fast_path:
            trace_payload["planner_config"] = {
                "FA_FASTPATH": fast_path,
                "hierarchical_flowdsl": True,
                "conditional_syntax": False,
                "dynamic_completion": dynamic_completion,
                "strict_mode": strict_mode,
                "global_decomposition": global_decomposition,
            }
            try:
                plan = plan_workflow(global_planner, planner,
                    planning_instruction,
                    csv_paths,
                    input_names=list(tables),
                    public_resource_names=public_resource_names,
                    required_output_names=(list(task.output_contract.required_artifacts)
                        if task.output_contract.type == "workspace_files" else
                        [] if self.settings.answer_mode == "table_summary_answer" else list(task.output.names)),
                    resource_grounding_instruction=task.instruction,
                    output_dir=context.details_dir, task_id=safe_id,
                )
            finally:
                trace_payload["model_usage"] = llm.usage_snapshot()
        trace_payload["planner_trace"] = plan.get("trace", {}) if isinstance(plan, dict) else getattr(planner, "last_planning_trace", {})
        if not isinstance(plan, dict) and getattr(planner, "last_local_failure", None):
            trace_payload["planner_failure"] = dict(planner.last_local_failure)
        dsl = plan.get("dsl_code") if isinstance(plan, dict) else str(plan or "")
        trace_payload["dsl"] = dsl or None
        if not dsl:
            if getattr(planner, 'last_local_failure', {}).get('status') == 'needs_clarification':
                clarification = planner.last_local_failure
                raise RuntimeError('需要进一步确定：' + '；'.join(clarification['questions'])
                                   + '。' + clarification['reason'])
            raise RuntimeError("FlowAgent planner returned no DSL")

        # Persist generated DSL before execution so runtime failures do not
        # incorrectly appear as DSL-generation failures in evaluation.
        dsl_path = context.details_dir / f"{safe_id}.flowdsl"
        dsl_path.write_text(dsl + "\n", encoding="utf-8")

        artifact_bindings = ()
        if task.output_contract.type == "workspace_files":
            artifact_bindings = build_artifact_bindings(
                trace_payload["planner_trace"],
                task.output_contract.required_artifacts,
            )
            trace_payload["artifact_bindings"] = [
                binding.to_dict() for binding in artifact_bindings
            ]

        trace_payload["stage"] = "execution"
        self._write_trace(checkpoint_path, trace_payload)
        runtime_operators = planner.get_runtime_operators()
        execution_mode = str(self.settings.execution_mode).lower()
        if execution_mode not in {"serial", "parallel"}:
            raise ValueError("FlowAgent method_config.execution_mode must be serial or parallel")
        max_workers = int(self.internal.get("max_workers", 4))
        if max_workers < 1:
            raise ValueError("FlowAgent method_config.max_workers must be positive")
        fault_injections = self.fault_injections
        if not isinstance(fault_injections, list):
            raise ValueError("FlowAgent method_config.fault_injections must be a list")
        runtime_contracts_enabled = self.internal.get("runtime_contracts", True)
        if not isinstance(runtime_contracts_enabled, bool):
            raise ValueError("FlowAgent method_config.runtime_contracts must be true or false")
        trace_payload["planner_config"]["runtime_contracts"] = runtime_contracts_enabled
        replay_scope = str(self.internal.get("replay_scope", "selective")).lower()
        if replay_scope not in {"selective", "full_dag"}:
            raise ValueError(
                "FlowAgent method_config.replay_scope must be selective or full_dag"
            )
        trace_payload["planner_config"]["replay_scope"] = replay_scope

        def persist_execution_checkpoint(checkpoint: dict[str, Any]) -> None:
            trace_payload.setdefault("execution_checkpoints", []).append(checkpoint)
            trace_payload["stage"] = "execution"
            self._write_trace(checkpoint_path, trace_payload)

        executor = DSLExecutor(
            runtime_operators,
            healing_mode="off",
            trace_config=context.trace_config,
            trace_run_dir=context.run_dir,
            trace_task_id=task.task_id,
            planning_trace=trace_payload.get("planner_trace", {}),
            execution_mode=execution_mode,
            max_workers=max_workers,
            bounded_recovery=False,
            fault_injections=fault_injections,
            execution_checkpoint_callback=persist_execution_checkpoint,
            runtime_contracts_enabled=runtime_contracts_enabled,
            replay_scope=replay_scope,
        )
        try:
            execution_result = executor.run(dsl, tables)
            trace_payload["execution_success"] = True
        finally:
            trace_payload["executor_trace"] = executor.last_trace
            trace_payload["hierarchical_execution"] = executor.last_hierarchical_trace
            trace_payload["artifact_store_snapshot"] = executor.last_artifact_store_snapshot
            trace_payload["runtime_contract_report"] = executor.last_runtime_contract_report
            trace_payload["localization_report"] = executor.last_localization_report
            context.details_dir.mkdir(parents=True, exist_ok=True)
            runtime_path = context.details_dir / f"{safe_id}.runtime.json"
            runtime_payload = {
                "execution_trace": executor.last_hierarchical_trace,
                "runtime_contract": executor.last_runtime_contract_report,
                "localization": executor.last_localization_report,
            }
            runtime_path.write_text(
                json.dumps(_serialize(runtime_payload), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

        global_result_plan = trace_payload["planner_trace"].get("global_plan", {})
        final_refs = set(global_result_plan.get("output_tables", []))
        result_context = {f"{subtask['id']}_{name}": subtask.get("goal", "")
                          for subtask in global_result_plan.get("subtasks", [])
                          for name in subtask.get("outputs", [])
                          if f"{subtask['id']}.{name}" in final_refs}
        if self.settings.answer_mode == "table_summary_answer" and task.output_contract.type != "workspace_files":
            from flowagent.core.answer.focused_table_answer import answer_from_focused_table, project_empty_outlier_count
            # 可选回答模式读取执行后的终端表；不改变算子计算，也不读取评估 Gold。
            trace_payload["stage"] = "focused_table_answer"
            answer_result, projection = project_empty_outlier_count(
                task.instruction, execution_result,
                (executor.last_hierarchical_trace or {}).get("execution_graph", {}), task.output.names,
            )
            if projection:
                trace_payload["answer_evidence_projection"] = projection
            answer, answer_trace = answer_from_focused_table(
                llm, task.instruction, answer_result,
                output_description=task.output_contract.description,
                output_format=task.output.format, output_names=task.output.names,
                result_context=result_context,
            )
            trace_payload["answer_extraction"] = answer_trace
            trace_payload["complete_task_success"] = True
            trace_payload["model_usage"] = llm.usage_snapshot()
            return answer, dsl, ()

        serialized = _serialize(execution_result)
        answer_resolution: list[dict[str, Any]] = []
        # Workspace-file tasks are materialized from terminal table artifacts.
        # Their intermediate table outputs are not scalar answers and therefore
        # must not be forced through field-based AnswerBinding resolution.
        if task.output_contract.type == "workspace_files":
            bound_answers: dict[str, Any] = {}
        else:
            try:
                bound_answers = _resolve_answer_bindings(
                    execution_result,
                    trace_payload.get("planner_trace", {}),
                    strict_mode=strict_mode,
                    resolution_trace=answer_resolution,
                    apply_formatting=False,
                )
            except (KeyError, ValueError, TypeError) as exc:
                if strict_mode or task.output.format != "tagged" or not task.output.names:
                    raise
                # Execution already finished. Repair only answer-to-evidence
                # selection, never rerun or alter the numerical computation.
                bound_answers = {}
                trace_payload["answer_binding_fallback"] = {
                    "error_type": type(exc).__name__, "error": str(exc),
                    "mode": "validated_evidence_selection",
                }
        trace_payload["answer_bindings_result"] = _serialize(bound_answers)
        trace_payload["answer_binding_resolution"] = _serialize(answer_resolution)
        trace_payload["alias_resolution"] = [] if strict_mode else [
            item for item in answer_resolution if item.get("fallback_used")
        ]
        if strict_mode:
            strict_report = build_strict_gate(
                planner_trace=trace_payload.get("planner_trace", {}),
                execution_result=getattr(executor, "last_all_flow_results", execution_result),
                runtime_operators=runtime_operators,
                hierarchical_trace=executor.last_hierarchical_trace or {},
                answer_resolution=answer_resolution,
            )
            trace_payload["strict_consistency"] = strict_report
            trace_payload["runtime_observed_states"] = strict_report.get(
                "runtime_observed_states", {}
            )
            trace_payload["state_schema_diff"] = strict_report.get(
                "state_schema_diff", []
            )
            trace_payload["contract_override_audit"] = strict_report.get(
                "contract_override_audit", []
            )
            self._write_trace(checkpoint_path, trace_payload)
            require_runtime_gates(strict_report)
        trace_payload["execution_result_summary"] = (
            executor.last_trace[-1]["result_summary"] if executor.last_trace else {}
        )
        if task.output_contract.type == "workspace_files":
            trace_payload["stage"] = "materialization"
            materialization_started = time.perf_counter()
            result_artifacts = materialize_required_artifacts(
                getattr(executor, "last_all_flow_results", execution_result),
                artifact_bindings,
                workspace=context.workspace_dir / safe_id,
                run_dir=context.run_dir,
            )
            trace_payload["materialization_seconds"] = round(
                time.perf_counter() - materialization_started, 6
            )
            trace_payload["complete_task_success"] = True
            trace_payload["materialized_artifacts"] = [
                artifact.metadata for artifact in result_artifacts
            ]
            trace_payload["model_usage"] = llm.usage_snapshot()
            return None, dsl, result_artifacts

        deterministic_answer = _render_bound_answer_template(
            task.instruction,
            bound_answers,
            output_names=task.output.names,
            presentation_trace=trace_payload.setdefault("output_presentation", []),
            presentation_contract=task.output_contract.description,
        )
        if trace_payload["output_presentation"]:
            from flowagent.utils.audit import audit
            audit("output_presentation", operations=trace_payload["output_presentation"])
        if deterministic_answer is not None:
            trace_payload["stage"] = "deterministic_answer_rendering"
            trace_payload["complete_task_success"] = True
            trace_payload["model_usage"] = llm.usage_snapshot()
            return deterministic_answer, dsl, ()

        if task.output.format == "tagged" and task.output.names:
            from flowagent.core.answer.evidence_answer import extract_evidence_answer
            trace_payload["stage"] = "answer_evidence_selection"
            answer, evidence_trace = extract_evidence_answer(
                llm, task.instruction, execution_result, bound_answers, task.output.names,
            )
            trace_payload["answer_extraction"] = evidence_trace
            trace_payload["complete_task_success"] = True
            trace_payload["model_usage"] = llm.usage_snapshot()
            return answer, dsl, ()


        from flowagent.core.table_summary import execution_shape, scalar_answer_evidence
        extraction_prompt = (
            "只返回输出契约要求的最终答案，不添加解释。\n\n"
            f"任务：\n{task.instruction}\n\n"
            f"输出契约：\n{task.output_contract.description}\n\n"
            f"确定性绑定的答案数值：\n"
            f"{json.dumps(scalar_answer_evidence(_serialize(bound_answers)), ensure_ascii=False)}\n\n"
            f"各交付结果所属子任务：\n{json.dumps(result_context, ensure_ascii=False)}\n\n"
            f"具名执行结果：\n{json.dumps(scalar_answer_evidence(serialized if isinstance(serialized, dict) else {}), ensure_ascii=False)[:12000]}\n\n"
            f"执行结果：\n{json.dumps(execution_shape(serialized), ensure_ascii=False)[:12000]}"
        )
        trace_payload["stage"] = "answer_extraction"
        answer = str(llm.call(extraction_prompt)).strip()
        if not answer:
            raise RuntimeError("FlowAgent answer extraction returned empty output")
        trace_payload["complete_task_success"] = True
        trace_payload["model_usage"] = llm.usage_snapshot()
        return answer, dsl, ()

    @staticmethod
    def _write_trace(path: Path, payload: dict[str, Any]) -> None:
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(_serialize(payload), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary.replace(path)

    def run(self, task: TaskSpec, context: RunContext) -> ResultSpec:
        started = time.perf_counter()
        workspace = context.task_workspace(task.task_id)
        safe_id = "".join(char if char.isalnum() or char in "-_." else "_" for char in task.task_id)
        context.details_dir.mkdir(parents=True, exist_ok=True)
        trace_path = context.details_dir / f"{safe_id}.json"
        trace_payload: dict[str, Any] = {
            "task_id": task.task_id,
            "stage": "input_mapping",
            "inputs": [],
            "dsl": None,
            "planner_trace": {},
            "planner_checkpoints": [],
            "executor_trace": [],
            "trace_config": context.trace_config.to_dict(),
        }
        try:
            self._write_trace(trace_path, trace_payload)
            tables: dict[str, pd.DataFrame] = {}
            csv_paths: list[str] = []
            destinations: set[Path] = set()
            public_resource_sections: list[str] = []
            public_resource_chars = 0
            for item in task.inputs:
                source = (PROJECT_ROOT / item.uri).resolve()
                if (
                    not source.is_file()
                    or not source.is_relative_to(PROJECT_ROOT)
                ):
                    raise ValueError(f"Missing task input: {item.uri}")
                logical_path = Path(item.logical_name.replace("/", os.sep))
                if logical_path.is_absolute() or ".." in logical_path.parts:
                    raise ValueError(f"Unsafe input logical_name: {item.logical_name}")
                is_csv = item.type.lower() == "csv" or source.name.lower().endswith(
                    (".csv", ".csv.gz")
                )
                if is_csv and not logical_path.name.lower().endswith((".csv", ".csv.gz")):
                    source_suffix = ".csv.gz" if source.name.lower().endswith(".csv.gz") else ".csv"
                    logical_path = logical_path.with_name(
                        logical_path.name + source_suffix
                    )
                destination = workspace / logical_path
                if destination in destinations or destination.exists():
                    raise FileExistsError(f"Duplicate input logical_name: {item.logical_name}")
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, destination)
                destinations.add(destination)
                if is_csv:
                    tables[item.logical_name] = pd.read_csv(destination)
                    csv_paths.append(str(destination.resolve()))
                elif source.suffix.lower() in {".md", ".txt", ".tex"}:
                    remaining = max(0, 40000 - public_resource_chars)
                    if remaining:
                        content = destination.read_text(
                            encoding="utf-8", errors="replace"
                        )[:remaining]
                        public_resource_sections.append(
                            f"--- {item.logical_name} ---\n{content}"
                        )
                        public_resource_chars += len(content)
                trace_payload["inputs"].append(
                    {
                        "logical_name": item.logical_name,
                        "source_uri": item.uri,
                        "workspace_path": logical_path.as_posix(),
                        "planner_role": "table" if is_csv else "staged_public_resource",
                    }
                )
                self._write_trace(trace_path, trace_payload)

            if not tables:
                raise ValueError("FlowAgent requires at least one public CSV table input")
            if public_resource_sections:
                trace_payload["_public_resource_context"] = "\n\n".join(
                    public_resource_sections
                )
                trace_payload["public_resource_context"] = {
                    "files": [
                        item["logical_name"]
                        for item in trace_payload["inputs"]
                        if item["planner_role"] == "staged_public_resource"
                        and Path(item["logical_name"]).suffix.lower()
                        in {".md", ".txt", ".tex"}
                    ],
                    "characters": public_resource_chars,
                    "truncated_at_characters": 40000,
                }
            trace_payload["_public_resource_names"] = [
                item["logical_name"]
                for item in trace_payload["inputs"]
                if item["planner_role"] == "staged_public_resource"
            ]

            from flowagent.core.trace.run_record import record
            manifest = trace_path.with_suffix(".run.json")
            trace_payload["run_record"] = manifest.name
            settings = dict(compact_binding=self.internal.get("compact_binding", False),
                            grammar=self.settings.grammar_specialization,
                            answer=self.settings.answer_mode, strict=self.internal.get("strict_mode", False),
                            state=self.internal.get("state_mode", "predicted"),
                            retrieval=self.settings.retrieval_mode,
                            global_decomposition=self.settings.global_decomposition,
                            dynamic_completion=self.settings.dynamic_completion)
            with record(manifest, task.task_id, "hierarchical", settings) as run:
                answer, dsl, result_artifacts = self._invoke_flowagent(
                    task, csv_paths, tables, trace_payload, context
                )
                run.update(status="success", usage=trace_payload.get("model_usage"))

            context.details_dir.mkdir(parents=True, exist_ok=True)
            dsl_path = context.details_dir / f"{safe_id}.flowdsl"
            dsl_path.write_text(str(dsl), encoding="utf-8")
            trace_payload["stage"] = "completed"
            trace_payload["status"] = ResultStatus.SUCCESS.value
            self._write_trace(trace_path, _compact_task_detail(trace_payload))
            return ResultSpec(
                benchmark=task.benchmark,
                task_id=task.task_id,
                method=self.name,
                status=ResultStatus.SUCCESS.value,
                answer=answer,
                artifacts=(
                    Artifact(
                        kind="flowdsl",
                        uri=dsl_path.relative_to(context.run_dir).as_posix(),
                        sha256=_sha256(dsl_path),
                        media_type="text/plain",
                    ),
                    *result_artifacts,
                ),
                workspace=None,
                trace={
                    "path": trace_path.relative_to(context.run_dir).as_posix(),
                    "execution_success": bool(trace_payload.get("execution_success")),
                    "complete_task_success": bool(
                        trace_payload.get("complete_task_success")
                    ),
                },
                usage=self._usage(trace_payload, started),
            )
        except Exception as exc:  # noqa: BLE001
            trace_payload["status"] = ResultStatus.ERROR.value
            trace_payload["error"] = str(exc)
            self._write_trace(trace_path, _compact_task_detail(trace_payload))
            return ResultSpec(
                benchmark=task.benchmark,
                task_id=task.task_id,
                method=self.name,
                status=ResultStatus.ERROR.value,
                workspace=None,
                trace={
                    "path": trace_path.relative_to(context.run_dir).as_posix(),
                    "execution_success": bool(trace_payload.get("execution_success")),
                    "complete_task_success": False,
                },
                usage=self._usage(trace_payload, started),
                error=str(exc),
            )

    @staticmethod
    def _usage(trace_payload: dict[str, Any], started: float) -> dict[str, Any]:
        hierarchical = trace_payload.get("hierarchical_execution", {})
        performance = hierarchical.get("performance", {}) if isinstance(hierarchical, dict) else {}
        node_trace = hierarchical.get("node_trace", []) if isinstance(hierarchical, dict) else []
        recovery = hierarchical.get("recovery_trace", {}) if isinstance(hierarchical, dict) else {}
        usage = {
            "execution_stage_seconds": round(
                float(performance.get("execution_stage_seconds", 0.0) or 0.0), 6
            ),
            "materialization_seconds": round(
                float(trace_payload.get("materialization_seconds", 0.0) or 0.0), 6
            ),
            "wall_seconds": round(time.perf_counter() - started, 6),
            "tool_calls": sum(
                1 for item in node_trace if item.get("status") == "committed"
            ),
            "repair_calls": len(recovery.get("events", []))
            if isinstance(recovery, dict)
            else 0,
        }
        usage.update(dict(trace_payload.get("model_usage", {})))
        return usage
