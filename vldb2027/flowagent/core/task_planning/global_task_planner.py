import os
import hashlib
import json
import re
from dataclasses import replace
from typing import Any, Dict, List, Mapping, Optional


from flowagent.core.task_planning.analysis_contract_normalizer import AnalysisContractNormalizer
from flowagent.core.task_planning.global_subtask_planner import GlobalSubtaskPlanner
from flowagent.core.task_planning.global_subtask_planner import PlanningClarificationRequired
from flowagent.core.operator_retrieval.input_binder import InputBinder
from flowagent.core.table_summary import read_table_summary, planning_schema, format_summary
from flowagent.schemas.planning import ArtifactSpec, PartialTraceCheckpoint, GlobalPlan, PlanningContext
from flowagent.core.task_planning.resource_grounding import grounding_from_data_context
from flowagent.utils.logger import logger
from flowagent.utils.audit import audit


class GlobalTaskPlanner:
    """Prepare data, normalize requirements and decompose the global task."""

    def __init__(self, llm_caller, checkpoint_callback=None, global_decomposition=True):
        self.llm_caller = llm_caller
        self.contract_normalizer = AnalysisContractNormalizer(llm_caller)
        self.global_subtask_planner = GlobalSubtaskPlanner(llm_caller if global_decomposition else None)
        self.input_binder = InputBinder()
        self.checkpoint_callback = checkpoint_callback
        self._checkpoint_sequence = 0
        self._checkpoint_log = []
        self.last_table_profiles = {}
        self.last_input_handles = {}
        self.last_planning_trace = {}

    def _checkpoint(
        self,
        stage: str,
        status: str,
        payload: Optional[Mapping[str, Any]] = None,
    ) -> None:
        """Persist an append-only planning checkpoint through the active Run."""
        audit("planning_checkpoint", stage=stage, status=status,
              payload_keys=sorted((payload or {}).keys()))
        self._checkpoint_sequence = getattr(self, "_checkpoint_sequence", 0) + 1
        checkpoint = PartialTraceCheckpoint(
            sequence=self._checkpoint_sequence,
            stage=stage,
            status=status,
            payload=dict(payload or {}),
        ).to_dict()
        if not hasattr(self, "_checkpoint_log"):
            self._checkpoint_log = []
        self._checkpoint_log.append(checkpoint)
        checkpoint_callback = getattr(self, "checkpoint_callback", None)
        if checkpoint_callback is not None:
            try:
                checkpoint_callback(checkpoint)
            except Exception as exc:  # checkpointing must not change planning semantics
                logger.warning(f"[Planner Trace] Failed to persist checkpoint: {exc}")

    def _prepare_table_context(
        self,
        main_table_id: str,
        logical_name: Optional[str] = None,
    ) -> Optional[tuple[Dict[str, Any], str]]:
        name = logical_name or os.path.splitext(os.path.basename(main_table_id))[0]
        summary = read_table_summary(name, main_table_id)
        schema = planning_schema(summary, f"contract.{name}")
        self.last_table_profiles[name] = schema
        table_schema = {main_table_id: schema}
        table_context_str = format_summary(table_schema)
        return table_schema, table_context_str

    def _prepare_table_contexts(
        self,
        csv_paths: List[str],
        input_names: Optional[List[str]],
    ) -> Optional[tuple[Dict[str, Any], str, Dict[str, ArtifactSpec]]]:
        names = list(input_names or ())
        if names and len(names) != len(csv_paths):
            raise ValueError("input_names must align one-to-one with csv_paths")
        if not names:
            names = [
                os.path.splitext(os.path.basename(path))[0]
                if len(csv_paths) == 1
                else f"table_{index}"
                for index, path in enumerate(csv_paths, 1)
            ]

        if len(csv_paths) == 1:
            try:
                prepared = self._prepare_table_context(csv_paths[0], names[0])
            except TypeError:
                # Backward-compatible test/adaptor seam for legacy one-argument
                # context providers; production Planner always uses two args.
                prepared = self._prepare_table_context(csv_paths[0])
            if prepared is None:
                return None
            table_schema, table_context = prepared
            first_schema = next(iter(table_schema.values()))
            input_artifacts = {
                names[0]: ArtifactSpec(
                    name=names[0],
                    kind="table",
                    available_fields=tuple(
                        str(value) for value in first_schema.get("columns", [])
                    ),
                )
            }
            return table_schema, table_context, input_artifacts

        table_schema: Dict[str, Any] = {}
        input_artifacts: Dict[str, ArtifactSpec] = {}
        for name, path in zip(names, csv_paths):
            raw_preview_data = planning_schema(read_table_summary(name, path), f"contract.{name}")
            self.last_table_profiles[name] = raw_preview_data
            table_schema[path] = raw_preview_data
            input_artifacts[name] = ArtifactSpec(
                name=name,
                kind="table",
                available_fields=tuple(
                    str(value) for value in raw_preview_data.get("columns", [])
                ),
            )
        return table_schema, format_summary(table_schema), input_artifacts

    @staticmethod
    def _repair_weighted_rating_reference_inputs(
        plan: GlobalPlan,
        contract_artifacts: Mapping[str, ArtifactSpec],
    ) -> GlobalPlan:
        """Ensure every WR Flow can access either constants or the raw reference table."""
        by_id = {item.id: item for item in plan.subtasks}
        repaired = []
        changed = False

        def upstream_fields(reference: str) -> set[str]:
            if reference.startswith("contract.") or "." not in reference:
                return set()
            source_id, output_name = reference.split(".", 1)
            source = by_id.get(source_id)
            spec = source.output_artifacts.get(output_name) if source else None
            return set(spec.available_fields) if spec else set()

        def scalar_formula_artifact(fields: set[str]) -> bool:
            return bool(fields) and all(
                re.search(
                    r"threshold|minimum|min_|percentile|quantile|mean|average",
                    field,
                    re.I,
                )
                for field in fields
            )

        for subtask in plan.subtasks:
            if not (
                re.search(r"\b(?:weighted rating|WR formula)\b", subtask.goal, re.I)
                and re.search(r"\b(?:apply|calculate|compute|formula)\b", subtask.goal, re.I)
            ):
                repaired.append(subtask)
                continue
            has_contract = any(
                str(reference).startswith("contract.")
                for reference in subtask.inputs.values()
            )
            has_constants = False
            for reference in subtask.inputs.values():
                fields = upstream_fields(str(reference))
                if (
                    any(re.search(r"threshold|minimum|min_", field, re.I) for field in fields)
                    and any(re.search(r"mean|average", field, re.I) for field in fields)
                ):
                    has_constants = True
                    break
            inputs = dict(subtask.inputs)
            input_artifacts = dict(subtask.input_artifacts)
            if not has_contract and not has_constants:
                reference_name = next(
                (
                    name
                    for name, spec in contract_artifacts.items()
                    if {"vote_count", "vote_average"}.issubset(spec.available_fields)
                ),
                "",
                )
                if reference_name:
                    parameter = "dataset_reference"
                    inputs[parameter] = f"contract.{reference_name}"
                    source_spec = contract_artifacts[reference_name]
                    input_artifacts[parameter] = ArtifactSpec(
                        name=parameter,
                        kind="table",
                        required_fields=("vote_count", "vote_average"),
                        available_fields=tuple(source_spec.available_fields),
                    )
                    has_contract = True
                    changed = True
            if has_contract:
                redundant = [
                    parameter
                    for parameter, reference in inputs.items()
                    if scalar_formula_artifact(upstream_fields(str(reference)))
                ]
                for parameter in redundant:
                    inputs.pop(parameter, None)
                    input_artifacts.pop(parameter, None)
                    changed = True
            revised = replace(
                subtask,
                inputs=inputs,
                input_artifacts=input_artifacts,
            )
            repaired.append(revised)
        if not changed:
            return plan
        valid_targets = {
            f"{subtask.id}.{parameter}"
            for subtask in repaired
            for parameter in subtask.inputs
        }
        dependencies = tuple(
            edge for edge in plan.dependencies if edge.target in valid_targets
        )
        return replace(plan, subtasks=tuple(repaired), dependencies=dependencies)

    def plan(
        self,
        user_query: str,
        csv_paths: List[str],
        input_names: Optional[List[str]] = None,
        public_resource_names: Optional[List[str]] = None,
        required_output_names: Optional[List[str]] = None,
        resource_grounding_instruction: Optional[str] = None,
    ) -> Optional[Dict]:
        self._checkpoint_sequence = 0
        self._checkpoint_log = []
        self.last_local_failure = {}
        self._checkpoint(
            "planning",
            "started",
            {"input_count": len(csv_paths), "input_names": list(input_names or ())},
        )
        logger.debug("-" * 50)
        logger.info(f"[Planner] New Task | Query: {user_query}")
        if not csv_paths:
            logger.error("[Phase 0] Failed: No file paths provided.")
            return None

        trace_info: Dict[str, Any] = {
            "planner_policy": {
                "fast_path": False,
                "python_analysis": False,
                "dynamic_script": bool(getattr(self, "dynamic_completion", False)),
                "strict_mode": bool(getattr(self, "strict_mode", False)),
                "conditional_syntax": False,
                "global_before_local": True,
            }
        }
        self.last_planning_trace = trace_info
        try:
            prepared = self._prepare_table_contexts(csv_paths, input_names)
            if prepared is None:
                return None
            table_schema, table_context_str, contract_input_artifacts = prepared
            from flowagent.core.task_planning.data_insights import derive_modeling_insights
            data_insights = derive_modeling_insights(user_query, table_schema)
            trace_info["data_quality_insights"] = data_insights
            if data_insights:
                audit("data_quality_insights", insights=data_insights)
            trace_info["table_context"] = {
                name: spec.to_dict() for name, spec in contract_input_artifacts.items()
            }

            contract_normalizer = getattr(
                self,
                "contract_normalizer",
                AnalysisContractNormalizer(),
            )
            planning_context = PlanningContext(
                question=user_query,
                tables=tuple({"name": name, "path": path, "columns": spec.available_fields}
                             for (name, spec), path in zip(contract_input_artifacts.items(), csv_paths)),
                table_summary=table_context_str,
                auxiliary_resources=tuple(public_resource_names or ()),
                output_resources=tuple(required_output_names or ()),
                grounding_instruction=resource_grounding_instruction or user_query,
                data_quality_insights=tuple(data_insights),
                output_rules=AnalysisContractNormalizer._output_rules(user_query),
            )
            grounding = grounding_from_data_context(user_query, planning_context.resource_context())
            generated = (contract_normalizer._fallback() if grounding["status"] == "fail"
                         else contract_normalizer.normalize(user_query, table_context_str))
            contract = generated.contract
            trace_info["contract_generation"] = generated.status
            trace_info["resource_grounding"] = grounding
            trace_info["contract"] = contract.to_dict()
            bind_contract_inputs = bool(input_names)
            contract_paths = {
                name: path
                for name, path in zip(contract_input_artifacts, csv_paths)
            }
            known_profiles = getattr(self, "last_table_profiles", {})
            profiles = {
                name: known_profiles[name]
                for name in contract_input_artifacts
                if name in known_profiles
            }
            binder = getattr(self, "input_binder", InputBinder())
            if set(profiles) == set(contract_input_artifacts):
                handles, declared_states = binder.build_handles(
                    contract_input_artifacts,
                    contract_paths,
                    profiles,
                )
            else:
                handles, declared_states = {}, {}
            self.last_input_handles = handles
            source_roots = binder.build_source_roots(
                contract_input_artifacts
            )
            trace_info["table_profiles"] = {
                name: profile["table_summary"] for name, profile in profiles.items()
            }
            trace_info["input_bindings"] = {
                name: handle.to_dict() for name, handle in handles.items()
            }
            trace_info["source_roots"] = {
                name: root.to_dict() for name, root in source_roots.items()
            }
            trace_info["declared_states"] = {
                name: state.to_dict() for name, state in declared_states.items()
            }
            global_plan = self.global_subtask_planner.plan(
                contract,
                csv_paths,
                input_names=input_names,
                bind_contract_inputs=bind_contract_inputs,
                table_context_str=table_context_str,
                planning_context=planning_context,
            )
            global_plan = self._repair_weighted_rating_reference_inputs(
                global_plan,
                contract_input_artifacts,
            )
            self._checkpoint(
                "global_plan",
                "completed",
                {
                    "subtask_count": len(global_plan.subtasks),
                    "subtasks": [item.id for item in global_plan.subtasks],
                    "global_plan": global_plan.to_dict(),
                    "source_roots": trace_info["source_roots"],
                },
            )
        except PlanningClarificationRequired as exc:
            trace_info['status'] = 'needs_clarification'
            trace_info['clarification'] = {'questions': exc.questions, 'reason': exc.reason}
            trace_info['global_plan_attempts'] = self.global_subtask_planner.last_attempts
            self._checkpoint('global_plan', 'needs_clarification', trace_info['clarification'])
            return None
        except Exception as exc:
            logger.exception(f"[Global Planner] Failed before local planning: {exc}")
            self._checkpoint("global_plan", "error", {"error": str(exc)})
            return None

        global_plan_payload = global_plan.to_dict()
        canonical_plan = json.dumps(
            global_plan_payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        trace_info["contract"] = contract.to_dict()
        trace_info["global_plan_attempts"] = self.global_subtask_planner.last_attempts
        trace_info["global_plan"] = {
            **global_plan_payload,
            "plan_hash": hashlib.sha256(canonical_plan.encode("utf-8")).hexdigest(),
            "validation": (
                self.global_subtask_planner.last_validation_report.to_dict()
                if self.global_subtask_planner.last_validation_report
                else {}
            ),
        }

        return {"global_plan": global_plan, "contract": contract, "planning_context": planning_context, "table_schema": table_schema,
                "contract_paths": contract_paths, "handles": handles, "declared_states": declared_states,
                "bind_contract_inputs": bind_contract_inputs, "trace": trace_info}
