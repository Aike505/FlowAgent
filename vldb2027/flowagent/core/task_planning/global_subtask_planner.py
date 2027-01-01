from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence

from flowagent.core.task_planning.global_plan_validator import GlobalPlanValidator, PlanValidationReport
from flowagent.prompts.global_subtask_planning import GLOBAL_SUBTASK_PLANNING_TEMPLATE
from flowagent.schemas.planning import (
    AnalysisContract,
    PlanningContext,
    PlanningRequest,
    AnswerBinding,
    ArtifactSpec,
    CompletionCondition,
    DependencyEdge,
    GlobalPlan,
    PlanningSchemaError,
    SubtaskSpec,
)
from flowagent.utils.llm_caller import ModelClient
from flowagent.utils.logger import logger


class PlanningClarificationRequired(PlanningSchemaError):
    """The question lacks information needed for a reliable analysis plan."""

    def __init__(self, questions, reason):
        self.questions = questions
        self.reason = reason
        super().__init__(reason)


class GlobalSubtaskPlanner:
    """Plan the Flow-level DAG before any local operator planning occurs."""

    def __init__(self, llm_caller: ModelClient | None = None):
        self.llm = llm_caller
        self.validator = GlobalPlanValidator()
        self.last_validation_report: PlanValidationReport | None = None
        self.last_attempts = []

    def plan(
        self,
        contract: AnalysisContract,
        csv_paths: Sequence[str],
        input_names: Sequence[str] | None = None,
        bind_contract_inputs: bool = False,
        table_context_str: str = "",
        planning_context: PlanningContext | None = None,
    ) -> GlobalPlan:
        if not csv_paths:
            raise ValueError("GlobalSubtaskPlanner requires at least one table input")

        if planning_context is None:
            raise ValueError("GlobalSubtaskPlanner requires a planning context")
        contract = PlanningRequest(contract, planning_context)
        names = list(input_names or ())
        if names and len(names) != len(csv_paths):
            raise ValueError("input_names must align one-to-one with csv_paths")
        if not names:
            names = [
                Path(path).stem if len(csv_paths) == 1 else f"table_{index}"
                for index, path in enumerate(csv_paths, 1)
            ]

        if self.llm is None:
            return self._single_subtask_fallback(contract, names, bind_contract_inputs)

        base_prompt = GLOBAL_SUBTASK_PLANNING_TEMPLATE.format(
            contract_json=json.dumps(contract.to_dict(), ensure_ascii=False, indent=2),
            question=planning_context.question,
            contract_inputs_json=json.dumps(names, ensure_ascii=False),
            table_context=table_context_str,
        )
        base_prompt += "\n原始表引用示例：" + json.dumps(
            {name: f"contract.{name}" for name in names}, ensure_ascii=False
        ) + "。inputs 绑定完整表，不要写成 表名.列名；列名只写在 input_fields。\n"
        validation_feedback = ""
        self.last_attempts = []
        last_error = "unknown Global Plan error"
        for attempt in range(1, 4):
            prompt = base_prompt
            if validation_feedback:
                prompt += (
                    "\nThe previous Global Plan was invalid. Correct this validation error "
                    "and return the full JSON object again:\n"
                    + validation_feedback
                )
            raw_output = self.llm.call(prompt)
            payload = self._parse_json_object(raw_output)
            attempt_record = {'raw': raw_output, 'parsed': payload}
            self.last_attempts.append(attempt_record)
            if not payload:
                last_error = "LLM output is not a valid Global Plan JSON object"
                validation_feedback = last_error
                logger.warning(
                    f"[Global Planner] Attempt {attempt}/3 failed: {last_error}"
                )
                continue

            if payload.get('status') == 'needs_clarification':
                questions = payload.get('questions')
                reason = str(payload.get('reason') or '').strip()
                if isinstance(questions, list) and questions and all(isinstance(q, str) and q.strip() for q in questions) and reason:
                    attempt_record['status'] = 'needs_clarification'
                    raise PlanningClarificationRequired(questions, reason)
                last_error = 'needs_clarification requires nonempty questions and reason'
                validation_feedback = last_error
                continue

            review_prompt = (
                '核对候选全局规划与原问题。只依据原问题、明确约束、表格摘要和候选规划，'
                '不得以候选规划中自行选出的字段证明用户已指定它们。'
                '如果计算结果依赖的问题关键选择未被确定，返回 needs_clarification 并提出具体问题；'
                '例如未指定降维的特征列而可选数值列不止一组时，不得自行默认全部数值列。'
                '如果存在需求遗漏、缺失的最终交付、下游信息不足、图表未声明 kind 为 plot，或多个独立标量被打包成单个标量或人为表格，返回 revise。'
                '输入充分且规划完整时返回 pass。只输出 JSON：'
                '{"status":"pass|revise|needs_clarification","questions":[],"reason":"简洁依据"}。\n'
                + json.dumps({'question': planning_context.question, 'contract': contract.to_dict(),
                              'table_context': table_context_str, 'candidate_plan': payload}, ensure_ascii=False)
            )
            review_raw = self.llm.call(review_prompt)
            review = self._parse_json_object(review_raw)
            attempt_record['semantic_review'] = {'raw': review_raw, 'parsed': review}
            if review.get('status') == 'needs_clarification':
                questions = review.get('questions')
                reason = str(review.get('reason') or '').strip()
                if isinstance(questions, list) and questions and all(isinstance(q, str) and q.strip() for q in questions) and reason:
                    attempt_record['status'] = 'needs_clarification'
                    raise PlanningClarificationRequired(questions, reason)
            if review.get('status') != 'pass':
                last_error = str(review.get('reason') or 'Semantic review did not return a valid pass or clarification')
                validation_feedback = last_error
                attempt_record['error'] = last_error
                continue

            try:
                plan = self._build_plan(
                    payload,
                    contract=contract,
                    contract_names=names,
                    bind_contract_inputs=bind_contract_inputs,
                )
                attempt_record['normalized'] = plan.to_dict()
                for task in plan.subtasks:
                    for name, spec in task.output_artifacts.items():
                        if spec.kind == 'scalar' and len(spec.available_fields) != 1:
                            raise PlanningSchemaError(f'{task.id}.{name}: scalar output must declare exactly one value; use separate named outputs')
                attempt_record['artifact_contracts'] = {
                    task.id: {'inputs': {name: spec.to_dict() for name, spec in task.input_artifacts.items()},
                              'outputs': {name: spec.to_dict() for name, spec in task.output_artifacts.items()}}
                    for task in plan.subtasks
                }
                from flowagent.core.task_planning.data_insights import attach_modeling_insights
                plan = attach_modeling_insights(plan, contract.data_context.get("data_quality_insights", []))
                self._validate_multi_source_intent(plan)
                self._validate_model_pipeline_scope(contract, plan)
                report = self.validator.validate(contract, plan)
                attempt_record['validation'] = report.to_dict()
                if report.blocking:
                    raise PlanningSchemaError(
                        "Global Plan validation failed: "
                        + json.dumps(report.to_dict(), ensure_ascii=False)
                    )
            except (KeyError, TypeError, ValueError, PlanningSchemaError) as exc:
                attempt_record['error'] = str(exc)
                last_error = str(exc)
                validation_feedback = last_error
                logger.warning(
                    f"[Global Planner] Attempt {attempt}/3 failed: {last_error}"
                )
                continue

            self.last_validation_report = report
            logger.info(
                f"[Global Planner] Decomposed request into {len(plan.subtasks)} subtask(s): "
                + ", ".join(f"{item.id}:{item.flow}" for item in plan.subtasks)
            )
            return plan

        raise PlanningSchemaError(
            f"GlobalSubtaskPlanner failed after 3 attempts: {last_error}"
        )

    @staticmethod
    def _validate_multi_source_intent(plan: GlobalPlan) -> None:
        """Reject coarse subtasks that merely bundle independent raw tables.

        A local Flow with multiple contract inputs must state how those inputs
        interact.  Otherwise load/parse work belongs in separate subtasks; the
        local compiler correctly treats untouched input parameters as an error.
        """
        relation_pattern = re.compile(
            r"\b(?:join|merge|match|combine|union|concatenate|compare|correlat|"
            r"align|lookup|cross)\w*\b",
            re.I,
        )
        for subtask in plan.subtasks:
            raw_references = {
                reference
                for reference in subtask.inputs.values()
                if str(reference).startswith("contract.")
            }
            if len(raw_references) <= 1 or relation_pattern.search(subtask.goal):
                continue
            raise PlanningSchemaError(
                f"Subtask {subtask.id} binds {len(raw_references)} independent "
                "contract inputs without an explicit join/merge/match/comparison "
                "relationship. Split raw-table load/parse/prepare work into "
                "one subtask per source."
            )

    @staticmethod
    def _validate_model_pipeline_scope(contract: AnalysisContract, plan: GlobalPlan) -> None:
        if not re.search(r"regression|回归", contract.instruction, re.I):
            return
        for subtask in plan.subtasks:
            original_metric = re.search(r"\b(?:MSE|RMSE|accuracy)\b|mean squared error|root mean square", contract.instruction, re.I)
            fits_model = re.search(r"\b(?:fit|train)\b.*\b(?:regression|model)\b|训练.*(?:回归|模型)", subtask.goal, re.I)
            has_metric = re.search(r"\b(?:MSE|RMSE|accuracy)\b|mean squared error|root mean square|均方|准确率", subtask.goal, re.I)
            if original_metric and fits_model and not has_metric:
                raise PlanningSchemaError("Model fitting and the requested evaluation metric must be one end-to-end subtask; include the original metric, split ratio, random seed, features and target in that goal.")
            if re.search(r"\bsplit\b|划分|拆分", subtask.goal, re.I) and not re.search(
                r"\b(?:fit|train|predict|evaluate|evaluation)\b|训练(?:模型|一个)|预测|评估", subtask.goal, re.I
            ):
                raise PlanningSchemaError(
                    "A regression train/test split must remain inside the same end-to-end "
                    "subtask as model fitting and evaluation. Merge split/train/evaluate "
                    "into one goal with the original features, target, seed, split ratio and metric."
                )

    def _build_plan(
        self,
        payload: Mapping[str, Any],
        contract: AnalysisContract,
        contract_names: Sequence[str],
        bind_contract_inputs: bool,
    ) -> GlobalPlan:
        raw_subtasks = payload.get("subtasks")
        if not isinstance(raw_subtasks, list) or not raw_subtasks:
            raise PlanningSchemaError("Global Plan must contain non-empty subtasks")

        subtasks: list[SubtaskSpec] = []
        used_flows: set[str] = set()
        for index, raw in enumerate(raw_subtasks, 1):
            if not isinstance(raw, Mapping):
                raise PlanningSchemaError("Each global subtask must be an object")
            if isinstance(raw.get("outputs"), Mapping):
                # The public plan has one output declaration; execution contracts
                # are derived here for the existing compiler and validator.
                raw = dict(raw)
                output_specs = raw["outputs"]
                raw["outputs"] = list(output_specs)
                artifacts = raw.get("input_artifacts", {})
                if not isinstance(artifacts, Mapping):
                    raise PlanningSchemaError("input_artifacts must be an object keyed by input name")
                raw["input_artifacts"] = {**artifacts, **{
                    name: {"required_fields": fields}
                    for name, fields in raw.get("input_fields", {}).items()
                    if name not in artifacts
                }}
                raw["output_artifacts"] = {
                    name: {"available_fields": spec.get("fields", []), "grain": spec.get("grain", []),
                           "kind": spec.get("kind", "table")}
                    for name, spec in output_specs.items()
                }
                raw["completion_condition"] = {
                    "non_empty": raw.get("non_empty", []),
                    "required_fields": {name: spec.get("fields", []) for name, spec in output_specs.items()},
                }
            subtask_id = f"S{index}"
            flow_base = self._identifier(
                raw.get("flow"), fallback=f"analyze_subtask_{index}"
            )
            flow = flow_base
            if flow in used_flows:
                flow = f"{flow_base}_s{index}"
            used_flows.add(flow)
            goal = str(raw.get("goal") or "").strip()
            if not goal:
                raise PlanningSchemaError(f"Subtask {subtask_id} has no goal")

            raw_outputs = raw.get("outputs")
            if not isinstance(raw_outputs, list) or not raw_outputs:
                raw_outputs = [f"subtask_{index}_result"]
            outputs = tuple(
                self._identifier(value, fallback=f"subtask_{index}_result")
                for value in raw_outputs
            )
            if len(set(outputs)) != len(outputs):
                raise PlanningSchemaError(f"Subtask {subtask_id} outputs must be unique")

            raw_inputs = raw.get("inputs")
            inputs = dict(raw_inputs) if isinstance(raw_inputs, Mapping) else {}
            inputs = {
                self._identifier(name, fallback=f"input_{position}"): str(reference)
                for position, (name, reference) in enumerate(inputs.items(), 1)
            }
            if bind_contract_inputs:
                # Contract tables are available to the planner, but a subtask
                # must explicitly declare only the sources it actually consumes.
                inputs = dict(inputs)
            else:
                inputs = {
                    name: reference
                    for name, reference in inputs.items()
                    if not reference.startswith("contract.")
                }

            input_artifacts = self._parse_artifact_specs(
                raw.get("input_artifacts"),
                names=tuple(inputs),
                required_side=True,
            )
            output_artifacts = self._parse_artifact_specs(
                raw.get("output_artifacts"),
                names=outputs,
                required_side=False,
            )
            covers = tuple(
                str(value).strip()
                for value in raw.get("covers", [])
                if str(value).strip()
            )
            if len(set(covers)) != len(covers):
                raise PlanningSchemaError(f"Subtask {subtask_id} covers must be unique")

            raw_completion = raw.get("completion_condition")
            raw_non_empty = (
                raw_completion.get("non_empty", [])
                if isinstance(raw_completion, Mapping)
                else []
            )
            non_empty = tuple(value for value in raw_non_empty if value in outputs)
            raw_required_fields = (
                raw_completion.get("required_fields", {})
                if isinstance(raw_completion, Mapping)
                else {}
            )
            required_fields = {
                output_name: tuple(str(value) for value in values)
                for output_name, values in raw_required_fields.items()
                if output_name in outputs and isinstance(values, list)
            }
            raw_result_type = (
                raw_completion.get("result_type", {})
                if isinstance(raw_completion, Mapping)
                else {}
            )
            result_type = {
                output_name: str(value)
                for output_name, value in raw_result_type.items()
                if output_name in outputs
            }
            completion = CompletionCondition(
                required_outputs=outputs,
                non_empty=non_empty,
                required_fields=required_fields,
                result_type=result_type,
            )
            answer_bindings = self._parse_answer_bindings(
                raw.get("answer_bindings"),
                outputs=outputs,
                required_fields=required_fields,
                output_resources=contract.data_context.get("output_resources", ()),
            )
            if not re.search(r"round|decimal|precision|小数|舍入|精度", contract.instruction, re.I):
                from dataclasses import replace
                answer_bindings = {name: replace(binding, formatting={key: value for key, value in binding.formatting.items() if key != "decimals"})
                                   for name, binding in answer_bindings.items()}
            subtasks.append(
                SubtaskSpec(
                    id=subtask_id,
                    flow=flow,
                    goal=goal,
                    inputs=inputs,
                    outputs=outputs,
                    completion_condition=completion,
                    input_artifacts=input_artifacts,
                    output_artifacts=output_artifacts,
                    covers=covers,
                    answer_bindings=answer_bindings,
                )
            )

        answer_names = [name for item in subtasks for name in item.answer_bindings]
        if len(answer_names) != len(set(answer_names)):
            raise PlanningSchemaError("Answer binding names must be unique across subtasks")
        subtasks = self._repair_exclusion_dependencies(subtasks)

        # LLM-provided IDs are normalized to S1..Sn.  Repair input references
        # that use those original IDs by position, then derive dependencies from
        # the bindings so the compiler has exactly one source of truth.
        known_ids = {subtask.id for subtask in subtasks}
        repaired: list[SubtaskSpec] = []
        for subtask in subtasks:
            normalized_inputs: dict[str, str] = {}
            for name, reference in subtask.inputs.items():
                if reference.startswith("contract."):
                    field = reference.split(".", 1)[1]
                    resolved_field = self._resolve_contract_name(field, contract_names)
                    if resolved_field is None:
                        raise PlanningSchemaError(
                            f"Unknown contract input in {subtask.id}: {reference}"
                        )
                    reference = f"contract.{resolved_field}"
                else:
                    named_table = self._resolve_contract_name(reference, contract_names)
                    if named_table is not None:
                        normalized_inputs[name] = f"contract.{named_table}"
                        continue
                    source_id = reference.split(".", 1)[0]
                    if source_id not in known_ids:
                        raise PlanningSchemaError(
                            f"Unknown upstream subtask in {subtask.id}: {reference}. "
                            f"Bind the complete input table using contract.<name> from {list(contract_names)}; "
                            "put column names in input_fields, not in the reference."
                        )
                normalized_inputs[name] = reference
            repaired.append(
                SubtaskSpec(
                    id=subtask.id,
                    flow=subtask.flow,
                    goal=subtask.goal,
                    inputs=normalized_inputs,
                    outputs=subtask.outputs,
                    completion_condition=subtask.completion_condition,
                    input_artifacts=subtask.input_artifacts,
                    output_artifacts=subtask.output_artifacts,
                    covers=subtask.covers,
                    answer_bindings=subtask.answer_bindings,
                )
            )

        contract_specs = contract.data_context.get("input_artifacts", {})
        if isinstance(contract_specs, Mapping):
            grounded_repaired: list[SubtaskSpec] = []
            for subtask in repaired:
                if subtask.inputs:
                    grounded_repaired.append(subtask)
                    continue
                mentioned = [
                    name
                    for name in contract_names
                    if re.search(
                        rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])",
                        subtask.goal,
                        re.I,
                    )
                ]
                source_name = mentioned[0] if len(mentioned) == 1 else ""
                declared_output_fields = {
                    str(field)
                    for spec in subtask.output_artifacts.values()
                    for field in spec.available_fields
                } | {
                    str(field)
                    for fields in subtask.completion_condition.required_fields.values()
                    for field in fields
                }
                if not source_name and declared_output_fields:
                    field_candidates = []
                    for candidate_name in contract_names:
                        raw_candidate = contract_specs.get(candidate_name, {})
                        candidate_fields = {
                            str(value)
                            for value in raw_candidate.get("available_fields", [])
                        } if isinstance(raw_candidate, Mapping) else set()
                        if declared_output_fields.issubset(candidate_fields):
                            field_candidates.append(candidate_name)
                    if len(field_candidates) == 1:
                        source_name = field_candidates[0]
                if not source_name:
                    grounded_repaired.append(subtask)
                    continue
                raw_spec = contract_specs.get(source_name, {})
                source_fields = {
                    str(value)
                    for value in raw_spec.get("available_fields", [])
                } if isinstance(raw_spec, Mapping) else set()
                requested_fields = tuple(
                    dict.fromkeys(
                        field
                        for spec in subtask.output_artifacts.values()
                        for field in spec.available_fields
                        if field in source_fields
                    )
                )
                grounded_repaired.append(
                    SubtaskSpec(
                        id=subtask.id,
                        flow=subtask.flow,
                        goal=subtask.goal,
                        inputs={"table": f"contract.{source_name}"},
                        outputs=subtask.outputs,
                        completion_condition=subtask.completion_condition,
                        input_artifacts={
                            "table": ArtifactSpec(
                                name="table",
                                required_fields=requested_fields,
                            )
                        },
                        output_artifacts=subtask.output_artifacts,
                        covers=subtask.covers,
                        answer_bindings=subtask.answer_bindings,
                    )
                )
            repaired = grounded_repaired

        dependencies = tuple(
            DependencyEdge(reference, f"{subtask.id}.{parameter}")
            for subtask in repaired
            for parameter, reference in subtask.inputs.items()
            if not reference.startswith("contract.")
        )
        plan = GlobalPlan(subtasks=tuple(repaired), dependencies=dependencies)
        plan = self._repair_explicit_contract_field_references(plan, contract)
        plan = self._repair_preserved_artifact_interfaces(plan, contract)
        plan = self._repair_redundant_ancestor_inputs(plan)
        plan = self._repair_requirement_coverage(plan, contract)
        return self._select_output_subtasks(plan, payload, contract)

    @staticmethod
    def _select_output_subtasks(plan: GlobalPlan, payload: Mapping[str, Any],
                                contract: AnalysisContract | None = None) -> GlobalPlan:
        """选择最终结果 Flow；缺省时优先使用答案绑定，否则选择依赖图叶节点。"""
        explicit = payload.get("output_subtasks")
        if explicit is None and isinstance(payload.get("output_tables"), list):
            explicit = list(dict.fromkeys(str(ref).split(".", 1)[0] for ref in payload["output_tables"]))
        if explicit is not None:
            if not isinstance(explicit, list) or not explicit or any(not isinstance(x, str) for x in explicit):
                raise PlanningSchemaError("output_subtasks must be a non-empty list of subtask IDs")
            selected = tuple(item.strip() for item in explicit)
            source = "model"
        else:
            bound = tuple(item.id for item in plan.subtasks if item.answer_bindings)
            consumed = {ref.split(".", 1)[0] for item in plan.subtasks for ref in item.inputs.values()
                        if not ref.startswith("contract.")}
            selected = bound or tuple(item.id for item in plan.subtasks if item.id not in consumed)
            source = "answer_bindings" if bound else "dependency_leaves"
        bound_ids = {item.id for item in plan.subtasks if item.answer_bindings}
        if bound_ids - set(selected):
            raise PlanningSchemaError(f"output_subtasks excludes answer bindings: {sorted(bound_ids - set(selected))}")
        explicit_tables = payload.get("output_tables")
        if explicit_tables is not None:
            if not isinstance(explicit_tables, list) or not explicit_tables or any(not isinstance(x, str) for x in explicit_tables):
                raise PlanningSchemaError("output_tables must be a non-empty list of named Flow outputs")
            tables = tuple(item.strip() for item in explicit_tables)
        else:
            # 一个 Flow 可能同时返回中间表和结果表；默认只交付最终返回口。
            tables_list = []
            for item in plan.subtasks:
                if item.id not in selected:
                    continue
                bound_outputs = tuple(dict.fromkeys(binding.flow_output for binding in item.answer_bindings.values()))
                tables_list.extend(f"{item.id}.{name}" for name in (bound_outputs or (item.outputs[-1],)))
            tables = tuple(tables_list)
        required_tables = {f"{item.id}.{binding.flow_output}" for item in plan.subtasks
                           for binding in item.answer_bindings.values()}
        if required_tables - set(tables):
            raise PlanningSchemaError(f"output_tables excludes answer bindings: {sorted(required_tables - set(tables))}")
        # 先检查模型选择确实引用存在的 Flow 返回口，再结合明确的答案契约过滤。
        proposed = replace(plan, output_subtasks=selected, output_tables=tables,
                           output_selection_source=source,
                           proposed_output_subtasks=selected, proposed_output_tables=tables)
        if explicit_tables is not None or contract is None:
            return proposed
        bindings = {name: f"{item.id}.{binding.flow_output}" for item in plan.subtasks
                    for name, binding in item.answer_bindings.items()}
        required_names = set(contract.output_rules)
        asks_table = bool(re.search(
            r"\b(?:return|provide|output|deliver|show|export|save|include)\b.{0,100}\b(?:table|dataframe|dataset|csv|spreadsheet)\b|(?:返回|输出|提供|展示|保存).{0,30}(?:表格|数据表|数据集)",
            contract.instruction, re.I | re.S))
        if required_names and required_names.issubset(bindings) and not asks_table:
            required = {bindings[name] for name in required_names}
            # 标量答案模板已被绑定覆盖时，不把被下游消费且没有绑定答案的上游表当成交付。
            consumed = {ref for item in plan.subtasks for ref in item.inputs.values() if not ref.startswith("contract.")}
            filtered = tuple(ref for ref in tables if ref in required or ref not in consumed)
            if filtered and filtered != tables and required.issubset(filtered):
                filtered_ids = {ref.split(".", 1)[0] for ref in filtered}
                return replace(proposed, output_subtasks=tuple(x for x in selected if x in filtered_ids),
                               output_tables=filtered, output_selection_source="model_filtered_by_answer_bindings")
        if required_names and not asks_table:
            # 表格总结模式没有逐答案绑定时，只在最终表的声明契约已覆盖全部公开答案字段的情况下，
            # 移除被其他流程消费的上游表；保留独立结果表和用户明确要求交付的表。
            consumed = {ref for item in plan.subtasks for ref in item.inputs.values()
                        if not ref.startswith("contract.")}
            independent = tuple(ref for ref in tables if ref not in consumed)
            declared = set()
            for item in plan.subtasks:
                for output in item.outputs:
                    if f"{item.id}.{output}" in independent:
                        declared.update(item.completion_condition.required_fields.get(output, ()))
            if independent and required_names.issubset(declared) and required_tables.issubset(independent):
                # 同一 Flow 可以返回多张表：只移除字段与公开答案完全无关、且有同一 Flow
                # 的兄弟输出承担答案字段的表；不同 Flow 的独立最终表始终保留。
                fields_by_ref = {f"{item.id}.{output}": set(item.completion_condition.required_fields.get(output, ()))
                                 for item in plan.subtasks for output in item.outputs}
                filtered = tuple(ref for ref in independent if ref in required_tables
                                 or not fields_by_ref.get(ref)
                                 or fields_by_ref.get(ref, set()) & required_names
                                 or not any(other != ref and other.split(".", 1)[0] == ref.split(".", 1)[0]
                                            and fields_by_ref.get(other, set()) & required_names for other in independent))
                if filtered != tables:
                    keep_ids = {ref.split(".", 1)[0] for ref in filtered}
                    return replace(proposed, output_subtasks=tuple(x for x in selected if x in keep_ids),
                                   output_tables=filtered,
                                   output_selection_source="model_filtered_by_output_contract")
        return proposed

    @staticmethod
    def _repair_explicit_contract_field_references(
        plan: GlobalPlan,
        contract: AnalysisContract,
    ) -> GlobalPlan:
        """Replace one hallucinated input field with the column named in the goal.

        The repair is deliberately narrow: it applies only to a contract input
        with exactly one unavailable required field and exactly one additional
        source column explicitly quoted or named in that subtask's goal.
        """
        raw_inputs = contract.data_context.get("input_artifacts", {})
        if not isinstance(raw_inputs, Mapping):
            return plan
        available_by_ref = {
            f"contract.{name}": tuple(
                str(value) for value in raw.get("available_fields", [])
            )
            for name, raw in raw_inputs.items()
            if isinstance(raw, Mapping)
        }
        changed = False
        repaired: list[SubtaskSpec] = []
        for subtask in plan.subtasks:
            input_artifacts = dict(subtask.input_artifacts)
            for parameter, reference in subtask.inputs.items():
                available = available_by_ref.get(reference, ())
                spec = input_artifacts.get(parameter)
                if not available or spec is None:
                    continue
                missing = [
                    field for field in spec.required_fields if field not in available
                ]
                if len(missing) != 1:
                    continue
                already_required = set(spec.required_fields) - set(missing)
                explicitly_named = [
                    field
                    for field in available
                    if field not in already_required
                    and re.search(
                        rf"(?<![A-Za-z0-9_]){re.escape(field)}(?![A-Za-z0-9_])",
                        subtask.goal,
                        re.I,
                    )
                ]
                if len(explicitly_named) != 1:
                    continue
                replacement = explicitly_named[0]
                required_fields = tuple(
                    replacement if field == missing[0] else field
                    for field in spec.required_fields
                )
                input_artifacts[parameter] = ArtifactSpec(
                    name=spec.name,
                    kind=spec.kind,
                    required_fields=required_fields,
                    available_fields=spec.available_fields,
                    grain=spec.grain,
                    keys=spec.keys,
                    description=spec.description,
                )
                changed = True
            repaired.append(
                SubtaskSpec(
                    id=subtask.id,
                    flow=subtask.flow,
                    goal=subtask.goal,
                    inputs=subtask.inputs,
                    outputs=subtask.outputs,
                    completion_condition=subtask.completion_condition,
                    input_artifacts=input_artifacts,
                    output_artifacts=subtask.output_artifacts,
                    covers=subtask.covers,
                    answer_bindings=subtask.answer_bindings,
                )
            )
        if not changed:
            return plan
        return GlobalPlan(subtasks=tuple(repaired), dependencies=plan.dependencies)

    @staticmethod
    def _repair_preserved_artifact_interfaces(
        plan: GlobalPlan,
        contract: AnalysisContract,
    ) -> GlobalPlan:
        """Carry only provably available fields through row-preserving subtasks."""
        def canonical_case(field: str) -> str:
            if not re.search(r"[\s-]", str(field)):
                return str(field)
            matches = list(
                re.finditer(
                    rf"(?<![A-Za-z0-9_]){re.escape(str(field))}(?![A-Za-z0-9_])",
                    contract.instruction,
                    re.I,
                )
            )
            return matches[-1].group(0) if matches else str(field)

        downstream_needs: dict[str, set[str]] = {}
        for subtask in plan.subtasks:
            for parameter, reference in subtask.inputs.items():
                spec = subtask.input_artifacts.get(parameter)
                downstream_needs.setdefault(reference, set()).update(
                    canonical_case(field)
                    for field in (spec.required_fields if spec is not None else ())
                )
            if len(subtask.inputs) == 1:
                # Output grain is necessarily an input requirement for a
                # one-input aggregation, even when the model forgets to repeat
                # those grouping columns in input_artifacts.
                reference = next(iter(subtask.inputs.values()))
                downstream_needs.setdefault(reference, set()).update(
                    field
                    for output_spec in subtask.output_artifacts.values()
                    for field in map(canonical_case, output_spec.grain)
                )
                if (
                    re.search(
                        r"\b(?:filter|format|project|email-level|marketable)\b",
                        subtask.goal,
                        re.I,
                    )
                    and not re.search(
                        r"\b(?:aggregat\w*|group(?:ed|ing)?\s+by|summari[sz]\w*)\b",
                        subtask.goal,
                        re.I,
                    )
                ):
                    downstream_needs.setdefault(reference, set()).update(
                        canonical_case(field)
                        for output_spec in subtask.output_artifacts.values()
                        for field in output_spec.available_fields
                    )

        raw_inputs = contract.data_context.get("input_artifacts", {})
        known: dict[str, set[str]] = {}
        if isinstance(raw_inputs, Mapping):
            for name, raw in raw_inputs.items():
                if isinstance(raw, Mapping):
                    known[f"contract.{name}"] = {
                        canonical_case(str(value))
                        for value in raw.get("available_fields", [])
                    }

        preservation_cues = (
            "create", "construct", "derive", "add ", "attach", "parse",
            "format", "filter", "sort", "order", "split",
            "enrich", "augment", "join",
            "bin", "bucket",
        )
        preserves_by_id = {
            subtask.id: (
                (any(cue in subtask.goal.lower() for cue in preservation_cues)
                 or bool(re.search(r"\b(?:per record|for each row|row[- ]?wise)\b", subtask.goal, re.I)))
                and not re.search(
                    r"\b(?:aggregat\w*|group(?:ed|ing)?\s+by|summari[sz]\w*)\b",
                    subtask.goal,
                    re.I,
                )
            )
            for subtask in plan.subtasks
        }
        # A field needed after several row-preserving transformations must be
        # carried through every intermediate artifact, even when the LLM only
        # declares it at the final consumer.  Propagate those needs backwards
        # first; the forward pass below still intersects them with fields
        # proven available from contract/upstream artifacts.
        for subtask in reversed(plan.subtasks):
            if not preserves_by_id[subtask.id]:
                continue
            needed_after = set().union(
                *(
                    downstream_needs.get(f"{subtask.id}.{output}", set())
                    for output in subtask.outputs
                )
            )
            if not needed_after:
                continue
            for reference in subtask.inputs.values():
                downstream_needs.setdefault(reference, set()).update(needed_after)

        repaired: list[SubtaskSpec] = []
        for subtask in plan.subtasks:
            input_artifacts = {
                name: ArtifactSpec(
                    name=spec.name,
                    kind=spec.kind,
                    required_fields=tuple(
                        canonical_case(field) for field in spec.required_fields
                    ),
                    available_fields=tuple(
                        canonical_case(field) for field in spec.available_fields
                    ),
                    grain=tuple(canonical_case(field) for field in spec.grain),
                    keys=tuple(canonical_case(field) for field in spec.keys),
                    description=spec.description,
                )
                for name, spec in subtask.input_artifacts.items()
            }
            input_fields: set[str] = set()
            for reference in subtask.inputs.values():
                input_fields.update(known.get(reference, set()))
            preserves = preserves_by_id[subtask.id]
            if preserves and len(subtask.inputs) == 1:
                parameter = next(iter(subtask.inputs))
                spec = input_artifacts.get(parameter, ArtifactSpec(name=parameter))
                declared_outputs = {
                    canonical_case(field)
                    for output_spec in subtask.output_artifacts.values()
                    for field in output_spec.available_fields
                }
                required = list(spec.required_fields)
                for field in sorted(declared_outputs & input_fields):
                    if field not in required:
                        required.append(field)
                input_artifacts[parameter] = ArtifactSpec(
                    name=spec.name,
                    kind=spec.kind,
                    required_fields=tuple(required),
                    available_fields=spec.available_fields,
                    grain=spec.grain,
                    keys=spec.keys,
                    description=spec.description,
                )
            output_artifacts: dict[str, ArtifactSpec] = {}
            for output_name in subtask.outputs:
                spec = subtask.output_artifacts.get(
                    output_name, ArtifactSpec(name=output_name)
                )
                fields = list(dict.fromkeys(
                    canonical_case(field) for field in spec.available_fields
                ))
                reference = f"{subtask.id}.{output_name}"
                if preserves and downstream_needs.get(reference):
                    for field in sorted(input_fields):
                        if field not in fields:
                            fields.append(field)
                    for field in sorted(downstream_needs.get(reference, set())):
                        if field in input_fields and field not in fields:
                            fields.append(field)
                output_artifacts[output_name] = ArtifactSpec(
                    name=spec.name,
                    kind=spec.kind,
                    required_fields=spec.required_fields,
                    available_fields=tuple(fields),
                    grain=tuple(canonical_case(field) for field in spec.grain),
                    keys=tuple(canonical_case(field) for field in spec.keys),
                    description=spec.description,
                )
                known[f"{subtask.id}.{output_name}"] = set(fields)
            repaired.append(
                SubtaskSpec(
                    id=subtask.id,
                    flow=subtask.flow,
                    goal=subtask.goal,
                    inputs=subtask.inputs,
                    outputs=subtask.outputs,
                    completion_condition=subtask.completion_condition,
                    input_artifacts=input_artifacts,
                    output_artifacts=output_artifacts,
                    covers=subtask.covers,
                    answer_bindings=subtask.answer_bindings,
                )
            )
        return GlobalPlan(subtasks=tuple(repaired), dependencies=plan.dependencies)

    @staticmethod
    def _repair_redundant_ancestor_inputs(plan: GlobalPlan) -> GlobalPlan:
        """Drop a direct ancestor input fully subsumed by another input."""
        by_id = {subtask.id: subtask for subtask in plan.subtasks}
        fields_by_ref = {
            f"{subtask.id}.{output}": set(
                subtask.output_artifacts.get(output, ArtifactSpec(name=output)).available_fields
            )
            for subtask in plan.subtasks
            for output in subtask.outputs
        }

        def ancestors(reference: str) -> set[str]:
            if reference.startswith("contract."):
                return set()
            source_id = reference.split(".", 1)[0]
            source = by_id.get(source_id)
            if source is None:
                return set()
            result = set(source.inputs.values())
            for upstream in source.inputs.values():
                result.update(ancestors(upstream))
            return result

        changed = False
        repaired: list[SubtaskSpec] = []
        for subtask in plan.subtasks:
            inputs = dict(subtask.inputs)
            input_artifacts = dict(subtask.input_artifacts)
            for parameter, reference in list(inputs.items()):
                spec = input_artifacts.get(parameter, ArtifactSpec(name=parameter))
                required = set(spec.required_fields)
                if not required:
                    continue
                subsumed = any(
                    other_reference != reference
                    and reference in ancestors(other_reference)
                    and required.issubset(fields_by_ref.get(other_reference, set()))
                    for other_reference in inputs.values()
                )
                if subsumed:
                    inputs.pop(parameter, None)
                    input_artifacts.pop(parameter, None)
                    changed = True
            repaired.append(
                SubtaskSpec(
                    id=subtask.id,
                    flow=subtask.flow,
                    goal=subtask.goal,
                    inputs=inputs,
                    outputs=subtask.outputs,
                    completion_condition=subtask.completion_condition,
                    input_artifacts=input_artifacts,
                    output_artifacts=subtask.output_artifacts,
                    covers=subtask.covers,
                    answer_bindings=subtask.answer_bindings,
                )
            )
        if not changed:
            return plan
        dependencies = tuple(
            DependencyEdge(reference, f"{subtask.id}.{parameter}")
            for subtask in repaired
            for parameter, reference in subtask.inputs.items()
            if not reference.startswith("contract.")
        )
        return GlobalPlan(subtasks=tuple(repaired), dependencies=dependencies)

    @staticmethod
    def _repair_requirement_coverage(
        plan: GlobalPlan,
        contract: AnalysisContract,
    ) -> GlobalPlan:
        """Attach an omitted requirement ID when one subtask already names it.

        This repairs bookkeeping only; it never creates a missing computation.
        Every omitted ID is assigned to the closest existing subtask. Artifact
        closure, interface sufficiency, local DSL validation, and the benchmark
        evaluator remain responsible for proving that computation exists.
        """
        covered = {item for subtask in plan.subtasks for item in subtask.covers}
        missing = [item for item in contract.requirements if item.id not in covered]
        if not missing:
            return plan

        def tokens(value: str) -> set[str]:
            text = str(value).lower()
            replacements = {
                "standard deviation": " std ",
                "average": " mean ",
                "without outliers": " filtered ",
            }
            for source, target in replacements.items():
                text = text.replace(source, target)
            ignored = {
                "the", "and", "for", "from", "with", "that", "this",
                "calculate", "compute", "return", "requested", "result",
                "data", "values", "value", "using", "after", "before",
            }
            return {
                item
                for item in re.findall(r"[a-z0-9_]+", text)
                if len(item) >= 3 and item not in ignored
            }

        additions: dict[str, list[str]] = {item.id: list(item.covers) for item in plan.subtasks}
        for requirement in missing:
            if re.search(r"\b(?:input|load|read|ingest)\b", requirement.description, re.I):
                contract_refs = [
                    str(reference)
                    for item in plan.subtasks
                    for reference in item.inputs.values()
                    if str(reference).startswith("contract.")
                ]
                named_refs = [
                    reference
                    for reference in dict.fromkeys(contract_refs)
                    if re.search(
                        rf"(?<![A-Za-z0-9_]){re.escape(reference.split('.', 1)[1])}"
                        rf"(?![A-Za-z0-9_])",
                        requirement.description,
                        re.I,
                    )
                ]
                candidates = [
                    item
                    for item in plan.subtasks
                    if any(reference in item.inputs.values() for reference in named_refs)
                ]
                if len(candidates) == 1:
                    additions[candidates[0].id].append(requirement.id)
                    continue
            single_unlabeled_contract = (
                len(contract.requirements) == 1
                and not any(item.covers for item in plan.subtasks)
            )
            if single_unlabeled_contract or (
                requirement.description
                == "Satisfy the complete analytical request and its output contract"
            ):
                consumed = {
                    reference
                    for item in plan.subtasks
                    for reference in item.inputs.values()
                    if not reference.startswith("contract.")
                }
                terminals = [
                    item
                    for item in plan.subtasks
                    if any(
                        f"{item.id}.{output}" not in consumed
                        for output in item.outputs
                    )
                ]
                target = terminals[-1] if terminals else plan.subtasks[-1]
                additions[target.id].append(requirement.id)
                continue
            requirement_text = f"{requirement.description} {requirement.deliverable}"
            requirement_tokens = tokens(requirement_text)
            deliverable = str(requirement.deliverable).strip().lower()
            scored: list[tuple[int, bool, int]] = []
            for index, subtask in enumerate(plan.subtasks):
                candidate_text = " ".join(
                    [
                        subtask.goal,
                        *subtask.outputs,
                        *(
                            field
                            for spec in subtask.output_artifacts.values()
                            for field in spec.available_fields
                        ),
                    ]
                )
                candidate_lower = candidate_text.lower()
                exact = bool(deliverable and deliverable in candidate_lower)
                scored.append(
                    (len(requirement_tokens & tokens(candidate_text)), exact, index)
                )
            scored.sort(key=lambda item: (item[1], item[0]), reverse=True)
            best_score, exact, best_index = scored[0]
            additions[plan.subtasks[best_index].id].append(requirement.id)

        if all(tuple(additions[item.id]) == item.covers for item in plan.subtasks):
            return plan
        repaired_subtasks = tuple(
            SubtaskSpec(
                id=item.id,
                flow=item.flow,
                goal=item.goal,
                inputs=item.inputs,
                outputs=item.outputs,
                completion_condition=item.completion_condition,
                input_artifacts=item.input_artifacts,
                output_artifacts=item.output_artifacts,
                covers=tuple(dict.fromkeys(additions[item.id])),
                answer_bindings=item.answer_bindings,
            )
            for item in plan.subtasks
        )
        return GlobalPlan(subtasks=repaired_subtasks, dependencies=plan.dependencies)

    @staticmethod
    def _resolve_contract_name(
        requested: str,
        contract_names: Sequence[str],
    ) -> str | None:
        """Resolve exact names or a unique alias with only the table suffix elided."""
        if requested in contract_names:
            return requested
        lowered = str(requested).replace("\\", "/").lower()
        exact_ci = [
            name
            for name in contract_names
            if str(name).replace("\\", "/").lower() == lowered
        ]
        if len(exact_ci) == 1:
            return exact_ci[0]

        suffixes = (".csv.gz", ".csv", ".tsv", ".xlsx", ".xls", ".parquet")

        def without_table_suffix(value: str) -> str:
            normalized = str(value).replace("\\", "/").lower()
            for suffix in suffixes:
                if normalized.endswith(suffix):
                    return normalized[: -len(suffix)]
            return normalized

        matches = [
            name
            for name in contract_names
            if without_table_suffix(name) == without_table_suffix(lowered)
        ]
        return matches[0] if len(matches) == 1 else None

    @staticmethod
    def _repair_exclusion_dependencies(
        subtasks: Sequence[SubtaskSpec],
    ) -> list[SubtaskSpec]:
        """Bind named upstream outlier evidence into exclusion subtasks.

        A downstream goal that says it excludes *identified* outliers is not
        authorized to redetect them with a different method.  When the model
        omits that edge, recover the nearest prior outlier artifact and expose
        it as an explicit ``exclusions`` Flow parameter.
        """
        repaired: list[SubtaskSpec] = []
        for subtask in subtasks:
            goal = str(subtask.goal)
            needs_prior_exclusions = bool(
                re.search(
                    r"\b(?:exclud(?:e|ing)|remov(?:e|ing))\b.*\b(?:identified|detected|outliers?)\b",
                    goal,
                    re.I,
                )
            )
            if not needs_prior_exclusions:
                repaired.append(subtask)
                continue

            candidate: tuple[SubtaskSpec, str, ArtifactSpec] | None = None
            for upstream in reversed(repaired):
                for output_name in upstream.outputs:
                    spec = upstream.output_artifacts.get(output_name)
                    evidence_text = " ".join(
                        [upstream.goal, output_name, spec.description if spec else ""]
                    )
                    if re.search(r"\boutlier", evidence_text, re.I):
                        candidate = (
                            upstream,
                            output_name,
                            spec or ArtifactSpec(name=output_name),
                        )
                        break
                if candidate is not None:
                    break
            if candidate is None:
                repaired.append(subtask)
                continue

            upstream, output_name, upstream_spec = candidate
            exclusion_reference = f"{upstream.id}.{output_name}"
            inputs = {
                name: reference
                for name, reference in subtask.inputs.items()
                if reference != exclusion_reference
            }
            input_artifacts = {
                name: spec
                for name, spec in subtask.input_artifacts.items()
                if subtask.inputs.get(name) != exclusion_reference
            }

            # Some generated plans incorrectly replace the raw table with the
            # outlier-only artifact. Recover the raw contract source from the
            # upstream detector so anti-join receives both sides.
            if not any(str(reference).startswith("contract.") for reference in inputs.values()):
                raw_parameter = "table"
                raw_reference = next(
                    (
                        reference
                        for reference in upstream.inputs.values()
                        if str(reference).startswith("contract.")
                    ),
                    "",
                )
                if raw_reference:
                    inputs[raw_parameter] = raw_reference
                    upstream_parameter = next(
                        (
                            name
                            for name, reference in upstream.inputs.items()
                            if reference == raw_reference
                        ),
                        "",
                    )
                    raw_spec = upstream.input_artifacts.get(upstream_parameter)
                    input_artifacts[raw_parameter] = ArtifactSpec(
                        name=raw_parameter,
                        kind=raw_spec.kind if raw_spec else "table",
                        required_fields=tuple(raw_spec.required_fields) if raw_spec else (),
                        available_fields=tuple(raw_spec.available_fields) if raw_spec else (),
                        grain=tuple(raw_spec.grain) if raw_spec else (),
                        keys=tuple(raw_spec.keys) if raw_spec else (),
                        description=raw_spec.description if raw_spec else "Raw analysis table",
                    )

            parameter = "exclusions"
            suffix = 2
            while parameter in inputs:
                parameter = f"exclusions_{suffix}"
                suffix += 1
            inputs[parameter] = exclusion_reference
            key_fields = tuple(upstream_spec.keys or upstream_spec.grain)
            input_artifacts[parameter] = ArtifactSpec(
                name=parameter,
                kind=upstream_spec.kind,
                required_fields=key_fields or tuple(upstream_spec.available_fields),
                available_fields=tuple(upstream_spec.available_fields),
                grain=tuple(upstream_spec.grain),
                keys=tuple(upstream_spec.keys),
                description=(
                    "Named upstream exclusion evidence; consume with an anti-join "
                    "on shared keys and do not redetect outliers."
                ),
            )
            output_artifacts = dict(subtask.output_artifacts)
            completion_condition = subtask.completion_condition
            answer_bindings = dict(subtask.answer_bindings)
            requested_statistics = [
                name
                for name, pattern in (
                    ("mean", r"\bmean\b|\baverage\b"),
                    ("std", r"\bstd\b|standard deviation"),
                )
                if re.search(pattern, subtask.goal, re.I)
            ]
            if requested_statistics and len(subtask.outputs) == 1:
                output = subtask.outputs[0]
                previous_spec = output_artifacts.get(output)
                output_artifacts[output] = ArtifactSpec(
                    name=output,
                    kind=previous_spec.kind if previous_spec else "table",
                    available_fields=tuple(requested_statistics),
                    description="Statistics computed after applying named exclusions.",
                )
                completion_condition = CompletionCondition(
                    required_outputs=subtask.outputs,
                    non_empty=subtask.completion_condition.non_empty,
                    required_fields={output: tuple(requested_statistics)},
                    result_type=subtask.completion_condition.result_type,
                )
                answer_bindings = {
                    name: AnswerBinding(
                        answer_name=binding.answer_name,
                        flow_output=binding.flow_output,
                        field=(
                            "std"
                            if re.search(r"(?:std|stdev|standard_deviation)", name, re.I)
                            else (
                                "mean"
                                if re.search(r"(?:mean|average)", name, re.I)
                                else binding.field
                            )
                        ),
                        row_selector={},
                        cast=binding.cast,
                        formatting=binding.formatting,
                        cardinality=binding.cardinality,
                    )
                    for name, binding in answer_bindings.items()
                }
            repaired.append(
                SubtaskSpec(
                    id=subtask.id,
                    flow=subtask.flow,
                    goal=(
                        subtask.goal
                        + "; consume the named exclusions artifact with an anti-join "
                        "on shared keys and do not redetect outliers"
                    ),
                    inputs=inputs,
                    outputs=subtask.outputs,
                    completion_condition=completion_condition,
                    input_artifacts=input_artifacts,
                    output_artifacts=output_artifacts,
                    covers=subtask.covers,
                    answer_bindings=answer_bindings,
                )
            )
        return repaired

    @staticmethod
    def _parse_answer_bindings(
        raw_bindings: Any,
        outputs: Sequence[str],
        required_fields: Mapping[str, tuple[str, ...]],
        output_resources: Sequence[str] = (),
    ) -> dict[str, AnswerBinding]:
        parsed: dict[str, AnswerBinding] = {}
        filtered_internal = False
        if isinstance(raw_bindings, Mapping):
            for raw_name, raw in raw_bindings.items():
                if not isinstance(raw, Mapping):
                    continue
                answer_name = str(raw_name)
                flow_output = str(raw.get("output") or raw.get("flow_output") or "")
                public_names = {re.sub(r"[^a-z0-9]", "", Path(str(name)).stem.lower()) for name in output_resources}
                internal = bool(re.fullmatch(r"(?:trained_)?model(?:_object|_coefficients)?|train(?:ing)?_data|test(?:ing)?_data|train_test_split|comparison(?:_result)?", answer_name, re.I))
                if public_names and internal and re.sub(r"[^a-z0-9]", "", answer_name.lower()) not in public_names:
                    filtered_internal = True
                    continue
                if flow_output not in outputs:
                    declared_outputs = {str(value) for value in output_resources if Path(str(value)).suffix}
                    if answer_name in declared_outputs or flow_output in declared_outputs:
                        continue
                    raise PlanningSchemaError(
                        f"AnswerBinding {answer_name} references unknown Flow output "
                        f"{flow_output!r}"
                    )
                row_selector = raw.get("row_selector", {})
                if isinstance(row_selector, Mapping) and any(isinstance(value, (Mapping, list, tuple)) for value in row_selector.values()):
                    raise PlanningSchemaError(f"AnswerBinding {answer_name} supports scalar equality selectors only")
                formatting = raw.get("formatting", {})
                parsed[answer_name] = AnswerBinding(
                    answer_name=answer_name,
                    flow_output=flow_output,
                    field=str(raw.get("field") or ""),
                    row_selector=dict(row_selector)
                    if isinstance(row_selector, Mapping)
                    else {},
                    cast=str(raw.get("cast") or ""),
                    formatting=dict(formatting)
                    if isinstance(formatting, Mapping)
                    else {},
                    cardinality=str(raw.get("cardinality") or "scalar"),
                )
        if parsed or raw_bindings == {} or filtered_internal:
            return parsed

        # Compatibility migration for V1.1/V1.2 plans where answer names and
        # Flow artifacts were conflated.  A single declared field yields a
        # deterministic selector; otherwise the whole artifact is retained.
        for output in outputs:
            fields = tuple(required_fields.get(output, ()))
            parsed[output] = AnswerBinding(
                answer_name=output,
                flow_output=output,
                field=fields[0] if len(fields) == 1 else "",
            )
        return parsed

    @staticmethod
    def _parse_artifact_specs(
        raw_specs: Any,
        names: Sequence[str],
        required_side: bool,
    ) -> dict[str, ArtifactSpec]:
        if not isinstance(raw_specs, Mapping):
            return {}
        allowed = set(names)
        parsed: dict[str, ArtifactSpec] = {}
        for name, raw in raw_specs.items():
            normalized_name = str(name)
            if normalized_name not in allowed or not isinstance(raw, Mapping):
                continue

            def values(field_name: str) -> tuple[str, ...]:
                value = raw.get(field_name, [])
                if not isinstance(value, list):
                    return ()
                return tuple(dict.fromkeys(str(item) for item in value if str(item)))

            parsed[normalized_name] = ArtifactSpec(
                name=normalized_name,
                kind=str(raw.get("kind") or "table"),
                required_fields=values("required_fields") if required_side else (),
                available_fields=values("available_fields") if not required_side else (),
                grain=values("grain"),
                keys=values("keys"),
                description=str(raw.get("description") or ""),
            )
        return parsed

    @staticmethod
    def _parse_json_object(text: str) -> dict[str, Any]:
        if not isinstance(text, str):
            return {}
        candidate = text.strip()
        if "```" in candidate:
            match = re.search(r"```(?:json)?\s*(.*?)```", candidate, re.DOTALL | re.I)
            if match:
                candidate = match.group(1).strip()
        try:
            parsed = json.loads(candidate)
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            start = candidate.find("{")
            end = candidate.rfind("}")
            if start < 0 or end <= start:
                return {}
            try:
                parsed = json.loads(candidate[start : end + 1])
                return parsed if isinstance(parsed, dict) else {}
            except json.JSONDecodeError:
                return {}

    @staticmethod
    def _identifier(value: Any, fallback: str) -> str:
        normalized = re.sub(r"\W+", "_", str(value or "").strip(), flags=re.UNICODE)
        normalized = normalized.strip("_")
        if not normalized or not re.match(r"^[A-Za-z_]", normalized):
            normalized = fallback
        return normalized

    @staticmethod
    def _single_subtask_fallback(
        contract: AnalysisContract,
        names: Sequence[str],
        bind_contract_inputs: bool,
    ) -> GlobalPlan:
        inputs = (
            {name: f"contract.{name}" for name in names}
            if bind_contract_inputs
            else {}
        )
        output = "table_result"
        return GlobalPlan(
            output_subtasks=("S1",), output_tables=("S1.table_result",), output_selection_source="single_subtask",
            subtasks=(
                SubtaskSpec(
                    id="S1",
                    flow="analyze_table",
                    goal=contract.instruction,
                    inputs=inputs,
                    outputs=(output,),
                    completion_condition=CompletionCondition(
                        required_outputs=(output,)
                    ),
                    covers=tuple(item.id for item in contract.requirements),
                ),
            )
        )
