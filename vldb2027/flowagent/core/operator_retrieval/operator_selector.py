import json
import ast
import re
from dataclasses import replace
from typing import Any, Dict, List, Optional

import numpy as np


def _mentions_column(intent, column):
    return bool(re.search(rf"(?<![A-Za-z0-9_]){re.escape(str(column))}(?![A-Za-z0-9_])", str(intent), re.I))


def _grouping_requested(text):
    """识别分组描述；无法定位分组列时留给后续检索，而非退化成全表统计。"""
    return bool(re.search(r"\bgroup(?:ed|ing)?(?:\s+(?:rows?|data|records?|entries))?\s+by\b"
                          r"|\bfor\s+each\b|\bper\s+(?:group|country)\b|\bgrouped\b", str(text), re.I))

from flowagent.core.operator_cards.constraint_validator import ConstraintValidator
from flowagent.prompts.operator_selection import OPERATOR_SELECTION_TEMPLATE
from flowagent.prompts.batch_operator_selection import ARTIFACT_BINDING_RULES, SINGLE_ARTIFACT_BINDING_RULES
from flowagent.schemas.planning import ArtifactState, CapabilityNode, GroundingResult
from flowagent.utils.llm_caller import ModelClient
from flowagent.utils.logger import logger
from flowagent.utils.operator_utils import format_operator_signatures, format_retrieval_text
from flowagent.configuration import canonical_retrieval_mode


_BINDING_FIELDS = '"input_bindings":{},"result_ports":{},'


class OperatorSelector:
    """Selects concrete operators for each logical step."""

    def __init__(self, all_operators: Dict, llm_caller: ModelClient, *, retrieval_mode: str = "card_similarity",
                 retrieval_weights: Optional[Dict[str, float]] = None, rank_constant: int = 60,
                 frozen_candidates: bool = False):
        retrieval_mode = canonical_retrieval_mode(retrieval_mode)
        if retrieval_mode not in {"card_similarity", "name_card_fusion"}:
            raise ValueError("unsupported retrieval_mode")
        self.retrieval_mode = retrieval_mode
        self.retrieval_weights = dict({"card": 1.0, "name": 1.0} if retrieval_weights is None else retrieval_weights)
        self.rank_constant = rank_constant
        from flowagent.core.operator_retrieval.diagnostics import reciprocal_rank_fusion
        reciprocal_rank_fusion({"card": [], "name": []}, self.retrieval_weights, rank_constant=rank_constant)
        self.all_operators = {
            name: payload
            for name, payload in all_operators.items()
            if name not in {"python_analysis", "format_output_values"}
        }
        self.llm_caller = llm_caller
        self.validator = ConstraintValidator()
        self.last_failures: List[Dict[str, Any]] = []
        self.last_grounding_results: List[Dict[str, Any]] = []
        self._selection_reasons: Dict[str, Dict[str, Any]] = {}
        if not frozen_candidates:
            self._precompute_operator_embeddings()

    def _precompute_operator_embeddings(self):
        logger.debug("[OperatorSelector] Precomputing operator embeddings...")
        try:
            pending = []
            for op_name, op_data in self.all_operators.items():
                # Preserve explicitly supplied vectors, as before. Production
                # library payloads contain cards/code, not a provider index.
                if "embedding" in op_data:
                    continue
                card = op_data.get("card", {})
                pending.append((op_name, format_retrieval_text(card)))
            from flowagent.core.operator_retrieval.operator_embedding_cache import operator_vectors
            vectors, embedded = operator_vectors(self.llm_caller, pending)
            for name, vector in vectors.items():
                self.all_operators[name]["embedding"] = vector
            if self.retrieval_mode == "name_card_fusion":
                pending_names = [
                    (name, f"Operator name: {name}")
                    for name, data in self.all_operators.items()
                    if "name_embedding" not in data
                ]
                name_vectors, _ = operator_vectors(self.llm_caller, pending_names)
                for name, vector in name_vectors.items():
                    self.all_operators[name]["name_embedding"] = vector
            from flowagent.utils.audit import audit
            audit("operator_index", operators=len(vectors), embedded_items=embedded,
                        cache_hit=embedded == 0, cache_scope="process", provider_model=getattr(
                            getattr(self.llm_caller, "embed_conf", None), "model", None))
            logger.debug("[OperatorSelector] Embeddings precomputed successfully.")
        except Exception as exc:
            logger.error(f"[OperatorSelector] Failed to precompute embeddings: {exc}")

    def select_operators(
        self,
        plan_steps: List[Dict],
        table_context_str: str,
        table_schema: Dict,
        forced_bindings: Optional[Dict[int, Dict[str, Any]]] = None,
    ) -> List[Dict]:
        logger.debug(f"[OperatorSelector] Processing operator selection for {len(plan_steps)} steps...")
        execution_plan = []
        self.last_failures = []
        self.last_grounding_results = []
        self.last_plan_revisions = []
        self.last_batch_bindings = {}
        self._local_grammars = {}
        self._selection_reasons = {}
        forced_bindings = forced_bindings or {}
        # Call-local caches: category/global/reranking reuse the same query vector.
        self._query_vectors = {}
        self._query_embedding_attempted = set()
        batch_bindings = None
        self._prepare_query_batch(plan_steps, table_schema, forced_bindings)

        try:
            for step in plan_steps:
                step_id = step.get("step_id")
                intent = step.get("intent", "")
                category = step.get("category", "")
                category_hints = list(step.get("category_hints", [])) or [category]
                dependencies = step.get("dependencies", [])
                source_name = str(step.get("source_name") or "").strip()
                input_state = self._build_input_artifact_state(
                    dependencies,
                    execution_plan,
                    table_schema,
                    source_name=source_name,
                )
                if dependencies and getattr(self, "card_grounded_only", False):
                    raw_fields = [field for name in step.get("input_artifacts", [])
                                  for field in self._schema_fields(table_schema, name)]
                    if raw_fields:
                        input_state = replace(input_state, available_fields=tuple(dict.fromkeys(
                            (*input_state.available_fields, *raw_fields))))
                # Other Flow inputs may contain statistic-named columns such as
                # "mean". They are not inputs of this node just because the
                # instruction mentions calculating a mean on another branch.
                regex_columns = self._extract_columns_from_text(
                    intent, {"columns": list(input_state.available_fields)})
                declared_required_fields = [
                    str(value) for value in step.get("required_fields", [])
                ]
                from flowagent.core.operator_cards.field_contracts import resolve_metric_field
                declared_required_fields = [resolve_metric_field(field, input_state.available_fields)
                                            for field in declared_required_fields]
                # End-to-end regression already evaluated its held-out predictions.
                producers = [node for node in execution_plan if node.get("step_id") in dependencies]
                metric = ("rmse" if re.search(r"\brmse\b|root mean square", intent, re.I)
                          else "mse" if re.search(r"\bmse\b|mean squared error", intent, re.I)
                          else "prediction_accuracy" if "accuracy" in intent.lower() else "")
                evaluated_metric = (metric if metric in input_state.available_fields
                                    and any(node.get("operator_name") == "simple_regression" for node in producers)
                                    and re.search(r"evaluat|calculat|comput", intent, re.I) else "")
                if evaluated_metric and not getattr(self, 'card_grounded_only', False):
                    declared_required_fields = [evaluated_metric]
                scalar_comparison = (len(dependencies) == 2 and "missing_percentage" in input_state.available_fields
                    and bool(re.search(r"compar", intent, re.I)))
                if scalar_comparison and not getattr(self, 'card_grounded_only', False):
                    declared_required_fields = ["missing_percentage"]
                routing_columns = self._inherit_dependency_columns(
                    list(dict.fromkeys(declared_required_fields + regex_columns)),
                    dependencies,
                    execution_plan,
                )
                missing_fields = sorted(
                    set(declared_required_fields) - set(input_state.available_fields)
                )
                if missing_fields and not (dependencies and getattr(self, "card_grounded_only", False)):
                    failure = {
                        "step_id": step_id,
                        "type": "artifact_interface_gap",
                        "missing_fields": missing_fields,
                        "available_fields": list(input_state.available_fields),
                    }
                    self.last_failures.append(failure)
                    self.last_grounding_results.append(
                        GroundingResult(
                            capability_id=f"C{step_id}",
                            status="no_match",
                            diagnostic="grounding_failure",
                            rejection_reasons={
                                "artifact_state": f"missing fields: {missing_fields}"
                            },
                        ).to_dict()
                    )
                    logger.warning(
                        f"  -> Step {step_id}: required fields are unavailable: {missing_fields}"
                    )
                    continue

                selected_op_card = None
                suggested_params: Dict[str, Any] = {}

                candidate_names: List[str] = []
                rejection_reasons: Dict[str, str] = {}
                forced = forced_bindings.get(int(step_id)) if step_id is not None else None
                if evaluated_metric and not getattr(self, 'card_grounded_only', False):
                    forced = {"operator_name": "select_columns", "suggested_params": {"fields": [evaluated_metric]}}
                if scalar_comparison and not getattr(self, 'card_grounded_only', False):
                    forced = {"operator_name": "compare_scalar_values", "suggested_params": {
                        "left_col": "missing_percentage", "right_col": "missing_percentage"}}
                is_load_root = bool(step.get("deterministic_input_binding")) or (
                    not dependencies
                    and category == "table_query"
                    and (
                        bool(source_name)
                        or bool(re.search(r"\b(?:bind|load|read)\b", intent, flags=re.I))
                    )
                )
                if is_load_root and not getattr(self, "card_grounded_only", False):
                    selected_op_card = self.all_operators["load_table"]["card"]
                    # Bind from the declared artifact map, never its formatted
                    # prompt presentation (Markdown/JSON are interchangeable).
                    candidates = [key for key in table_schema if not source_name or
                                  str(key).replace("\\", "/").lower() == source_name.replace("\\", "/").lower()]
                    if not candidates and source_name:
                        candidates = [key for key in table_schema
                                      if str(key).replace("\\", "/").rsplit("/", 1)[-1].lower()
                                      == source_name.replace("\\", "/").rsplit("/", 1)[-1].lower()]
                    suggested_params = {"name": str(candidates[0])} if len(candidates) == 1 else {}
                    candidate_names = ["load_table"]
                elif forced:
                    forced_name = str(forced.get("operator_name") or "")
                    if forced_name in self.all_operators:
                        selected_op_card = self.all_operators[forced_name]["card"]
                        suggested_params = dict(forced.get("suggested_params", {}))
                        candidate_names = [forced_name]
                else:
                    explicit_columns = list(dict.fromkeys(declared_required_fields + regex_columns))
                    forced_name, forced_params = (None, {}) if getattr(self, 'card_grounded_only', False) else self._deterministic_intent_selection(intent, explicit_columns or routing_columns)
                    if forced_name and not self._operator_semantic_compatible(forced_name, intent)[0]:
                        forced_name = None
                    if forced_name:
                        selected_op_card = self.all_operators[forced_name]["card"]
                        suggested_params = forced_params
                        candidate_names = [forced_name]
                        logger.debug(
                            f"[OperatorSelector] Deterministic intent route for Step {step_id}: {forced_name}"
                        )
                    else:
                        candidates = self._build_soft_candidate_pool(
                            step.get("capability") or intent,
                            category_hints,
                        )
                        if candidates:
                            top_k_names = list(candidates)
                            candidate_names = list(top_k_names)
                            upstream_state = self._build_upstream_state_context(dependencies, execution_plan)
                            current_context = table_context_str
                            if getattr(self, "card_grounded_only", False):
                                from flowagent.core.table_summary import input_context, input_snapshot
                                snapshot = list(input_snapshot(step, table_schema, execution_plan))
                                current_context = input_context(step, table_schema, execution_plan, snapshot=snapshot)
                                upstream_state = json.dumps(self._binding_context(
                                    step, table_schema, execution_plan, snapshot=snapshot,
                                    compact=getattr(self, "compact_binding", False)), ensure_ascii=False)
                            if getattr(self, "grammar_specialization", False):
                                from flowagent.core.dsl.grammar_specialization import build_candidate_grammar, predict_local_grammar
                                from lark.exceptions import LarkError
                                try:
                                    candidate = build_candidate_grammar(top_k_names, self.all_operators)
                                    local = predict_local_grammar(candidate, intent, current_context + "\n" + upstream_state, self.llm_caller)
                                    self._local_grammars[step_id] = local
                                    top_k_names = local["selection"]["operators"]
                                    from flowagent.utils.audit import audit
                                    audit("grammar_specialization", step_id=step_id, directory=local["directory"], operators=top_k_names)
                                except (ValueError, TypeError, LarkError) as exc:
                                    logger.warning(f"Grammar specialization failed for step {step_id}: {exc}")
                                    self._selection_reasons[str(step_id)] = {"no_match_reason": str(exc)}
                                    top_k_names = []
                                batch_bindings = {}
                            elif batch_bindings is None:
                                batch_bindings = self._resolve_batch(
                                    plan_steps, table_context_str, table_schema,
                                    forced_bindings, execution_plan)
                            binding = batch_bindings.get(str(step_id))
                            if not top_k_names:
                                best_op_name, llm_params = None, {}
                            elif binding is not None:
                                best_op_name, llm_params = self._validate_selection(
                                    binding, step_id, intent, category, top_k_names)
                            else:
                                best_op_name, llm_params = self._select_best_op_with_llm(
                                    step_id=step_id,
                                    intent=intent,
                                    category=category,
                                    candidate_names=top_k_names,
                                    table_context_str=current_context,
                                    upstream_state_str=upstream_state,
                                )

                            if best_op_name and best_op_name in self.all_operators:
                                compatible, reason = self._operator_semantic_compatible(
                                    best_op_name,
                                    intent,
                                )
                                if compatible:
                                    selected_op_card = self.all_operators[best_op_name]["card"]
                                    suggested_params = llm_params
                                else:
                                    rejection_reasons[best_op_name] = reason
                                    remaining = [name for name in top_k_names if name != best_op_name]
                                    if remaining:
                                        alternative, alternative_params = self._select_best_op_with_llm(
                                            step_id, intent, category, remaining, current_context, upstream_state)
                                        if alternative:
                                            compatible, reason = self._operator_semantic_compatible(alternative, intent)
                                            if compatible:
                                                selected_op_card = self.all_operators[alternative]['card']
                                                suggested_params = alternative_params
                                            else:
                                                rejection_reasons[alternative] = reason

                if selected_op_card:
                    if not getattr(self, "card_grounded_only", False):
                        # 取最值行不能退化成只选列；复用上游明确的排序列，保留并列最值。
                        top_row = self._top_extreme_row_binding(intent, dependencies, execution_plan)
                        if top_row and "top_k" in self.all_operators:
                            selected_op_card = self.all_operators["top_k"]["card"]
                            suggested_params = top_row
                        if selected_op_card["name"] == "simple_regression":
                            if "[DATA_POLICY:missing_policy=impute]" in str(step.get("task_goal", "")):
                                suggested_params["missing_policy"] = "impute"
                                suggested_params = self._restore_model_feature_sources(
                                    suggested_params, input_state.available_fields, str(step.get("task_goal", "")))
                            else:
                                suggested_params = self._require_explicit_missing_policy(
                                    suggested_params, str(step.get("task_goal", "")))
                        if selected_op_card["name"] in {"descriptive_stats", "hypothesis_test", "simple_regression"} and "round_to" in suggested_params:
                            from flowagent.utils.audit import audit as emit_audit
                            emit_audit("deprecated_presentation_parameter_removed", operator=selected_op_card["name"],
                                       step_id=step_id, parameter="round_to")
                            suggested_params.pop("round_to")
                        if selected_op_card["name"] == "simple_regression" and "is_train" in input_state.available_fields:
                            suggested_params["split_col"] = "is_train"
                        method_context = f"{intent} {step.get('task_goal', '')}"
                        if (selected_op_card["name"] == "simple_regression"
                            and re.search(r"\blinear\s+regression\b", method_context, re.I)
                            and not re.search(r"\blogistic\s+regression\b", method_context, re.I)):
                            suggested_params["model"] = "linear"
                            if "accuracy" in method_context.lower():
                                suggested_params["evaluation_metric"] = "accuracy"
                        if selected_op_card["name"] == "descriptive_stats":
                            from flowagent.core.operator_cards.field_contracts import metric_key
                            supported = {"count", "mean", "std", "min", "max", "q1", "q3", "median", "skew", "kurtosis", "var", "sum", "iqr", "range"}
                            declared = [metric_key(field) for field in step.get("produced_fields", [])]
                            additions = [field for field in declared if field in supported]
                            if additions or suggested_params.get("stats"):
                                suggested_params["stats"] = list(dict.fromkeys(list(suggested_params.get("stats") or []) + additions))
                        for key in ("col", "col2", "columns", "fields", "features", "target", "source_col"):
                            value = suggested_params.get(key)
                            if isinstance(value, str):
                                suggested_params[key] = resolve_metric_field(value, input_state.available_fields)
                            elif isinstance(value, list):
                                suggested_params[key] = [resolve_metric_field(field, input_state.available_fields) for field in value]
                        suggested_params = self._preserve_explicit_correlation_method(
                            selected_op_card["name"],
                            intent,
                            suggested_params,
                        )
                        suggested_params = self._ground_semantic_output_parameters(
                            step,
                            input_state,
                            selected_op_card,
                            suggested_params,
                        )
                        if selected_op_card["name"] == "select_columns" and isinstance(suggested_params.get("fields"), list):
                            # 单输入下游明确需要的原始字段不能在投影时丢失；多输入不猜测字段来源。
                            needed = [field for child in plan_steps
                                      if child.get("dependencies") == [step_id]
                                      for field in child.get("required_fields", [])
                                      if field in input_state.available_fields]
                            # 后续数值转换可利用同名中位数字段验证区间文本；中间投影须保留该证据列。
                            for child in plan_steps:
                                if child.get("dependencies") != [step_id] or not re.search(
                                    r"\b(?:convert|cast|parse)\b.*\b(?:numeric|number|int64|integer|float|string|object)\b",
                                    str(child.get("intent", "")), re.I):
                                    continue
                                for field in child.get("required_fields", []):
                                    companion = f"{field}_median"
                                    if field in suggested_params["fields"] and companion in input_state.available_fields:
                                        needed.append(companion)
                            suggested_params["fields"] = list(dict.fromkeys(suggested_params["fields"] + needed))
                    final_target_columns = list(routing_columns)
                    for key in ("cols", "columns", "fields", "target_columns"):
                        value = suggested_params.get(key)
                        values = [value] if isinstance(value, str) else value
                        if isinstance(values, list):
                            final_target_columns.extend(field for field in values if isinstance(field, str))
                    final_target_columns = list(dict.fromkeys(final_target_columns))
                    if selected_op_card["name"] == "correlation_matrix" and suggested_params.get("cols"):
                        final_target_columns = list(dict.fromkeys(suggested_params["cols"]))
                    elif selected_op_card["name"] == "groupby_aggregate":
                        final_target_columns = list(
                            dict.fromkeys(
                                suggested_params.get("group_cols", [])
                                + list((suggested_params.get("agg_dict") or {}).keys())
                            )
                        )
                    for scalar_key in ("col", "source_col", "new_col"):
                        scalar_value = suggested_params.get(scalar_key)
                        if isinstance(scalar_value, str) and scalar_value not in final_target_columns:
                            final_target_columns.append(scalar_value)
                    execution_node = {
                        "step_id": step_id,
                        "intent": intent,
                        "category": category,
                        "category_hints": category_hints,
                        "operator_name": selected_op_card["name"],
                        "operator_card": selected_op_card,
                        "suggested_params": suggested_params,
                        "target_columns": final_target_columns,
                        "dependencies": dependencies,
                        "capability_node": CapabilityNode(
                            id=f"C{step_id}",
                            goal=intent,
                            category=category,
                            category_hints=tuple(category_hints),
                            dependencies=tuple(f"C{value}" for value in dependencies),
                            input_artifacts=tuple(
                                str(value) for value in step.get("input_artifacts", [])
                            ),
                            expected_output=str(step.get("expected_output", "")),
                            required_fields=tuple(declared_required_fields),
                            produced_fields=tuple(
                                str(value) for value in step.get("produced_fields", [])
                            ),
                        ).to_dict(),
                        "input_artifact_state": input_state.to_dict(),
                    }
                    # 模型理由只是待核查说明；参数经规则修改后记录最终值，避免把旧理由当证明。
                    proposal = self._selection_reasons.get(str(step_id), {})
                    if getattr(self, "card_grounded_only", False):
                        binding = forced or proposal
                        execution_node.update(input_bindings=binding.get("input_bindings", {}),
                                              result_ports=binding.get("result_ports", {}))
                    reason = proposal.get("reason", "")
                    if reason:
                        reason_source = "model_unverified"
                        if proposal.get("parameters") != suggested_params:
                            reason += " 系统随后按约束调整了参数；最终参数见本记录。"
                    else:
                        reason_source = "system_record"
                        reason = (f"针对步骤“{intent}”，规则或显式绑定选择算子 "
                                  f"{selected_op_card['name']}；最终参数为 "
                                  f"{json.dumps(suggested_params, ensure_ascii=False, default=str)}。"
                                  "参数依据需结合请求和输入字段核查。")
                    execution_node["selection_reason"] = reason
                    execution_node["selection_reason_source"] = reason_source
                    parameter_reason = proposal.get("parameter_reason", {})
                    if isinstance(parameter_reason, dict) and parameter_reason:
                        execution_node["parameter_reason"] = parameter_reason
                        execution_node["parameter_reason_source"] = "model_unverified"
                    if (not getattr(self, "card_grounded_only", False)
                            and selected_op_card["name"] == "independent_ttest" and len(dependencies) == 1
                            and all(suggested_params.get(key) in input_state.available_fields
                                    for key in ("col_a", "col_b"))):
                        # Two named sample columns can intentionally come from
                        # the same upstream table; preserve this explicit binding.
                        execution_node["input_bindings"] = {"sample_a": dependencies[0], "sample_b": dependencies[0]}
                    execution_node["predicted_state"] = self._propagate_artifact_state(
                        step,
                        input_state,
                        selected_op_card["name"],
                        suggested_params,
                        selected_op_card,
                    ).to_dict()
                    execution_node["output_artifact_state"] = execution_node["predicted_state"]
                    from flowagent.core.table_summary import output_summaries
                    execution_node["table_summaries"] = output_summaries(execution_node, step, table_schema, execution_plan)
                    if forced and "output_artifact_state" in forced:
                        execution_node["output_artifact_state"] = forced["output_artifact_state"]
                        execution_node["table_summaries"] = forced.get("table_summaries", {})
                        execution_node["summary_observed"] = forced.get("summary_observed", False)
                    execution_plan.append(execution_node)
                    self.last_grounding_results.append(
                        GroundingResult(
                            capability_id=f"C{step_id}",
                            candidates=tuple(candidate_names),
                            selected_operator=selected_op_card["name"],
                            parameters=dict(suggested_params),
                            selection_reason=reason,
                            selection_reason_source=reason_source,
                            parameter_reason=proposal.get("parameter_reason", {}),
                            rejection_reasons=rejection_reasons,
                            status="selected",
                            diagnostic="registered_or_run_local_match",
                        ).to_dict()
                    )
                    logger.debug(
                        f"  -> Step {step_id}: Op <g>{selected_op_card['name']}</g> | "
                        f"Params: {json.dumps(suggested_params, ensure_ascii=False) if suggested_params else 'None'}"
                    )
                else:
                    diagnostic, audit = self._diagnose_no_match(
                        intent,
                        category_hints,
                        candidate_names,
                    )
                    failure = {
                        "step_id": step_id,
                        "type": diagnostic,
                        "intent": intent,
                        "candidates": candidate_names,
                        "registry_audit": audit,
                        "reason": self._selection_reasons.get(str(step_id), {}).get("no_match_reason", ""),
                    }
                    self.last_failures.append(failure)
                    self.last_grounding_results.append(
                        GroundingResult(
                            capability_id=f"C{step_id}",
                            candidates=tuple(candidate_names),
                            rejection_reasons=rejection_reasons,
                            status="no_match",
                            diagnostic=diagnostic,
                        ).to_dict()
                    )
                    logger.warning(f"  -> Step {step_id}: Match failed. No operator assigned.")

            self._preserve_model_target_in_projection(execution_plan)
            return execution_plan
        except Exception as exc:
            logger.error(f"[OperatorSelector] Selection pipeline crashed: {exc}")
            return execution_plan

    @staticmethod
    def _restore_model_feature_sources(params, available_fields, goal):
        """端到端独热编码接收原始类别列，不接收尚不存在的虚拟列。"""
        params = dict(params)
        features = params.get("features")
        if params.get("encoding") != "onehot" or not isinstance(features, list):
            return params
        grounded = []
        for field in features:
            if field in available_fields:
                grounded.append(field)
                continue
            sources = [name for name in available_fields if str(field).startswith(str(name) + "_")
                       and _mentions_column(goal, name)]
            if len(sources) != 1:
                return params
            grounded.append(sources[0])
        params["features"] = list(dict.fromkeys(grounded))
        return params

    @staticmethod
    def _require_explicit_missing_policy(params, public_goal):
        """未获公开请求授权时，不将缺失值删除或填补作为隐式模型参数。"""
        params = dict(params)
        policy = params.get("missing_policy")
        if policy not in {"drop", "impute"}:
            return params
        text = public_goal.lower()
        negative = re.search(r"\b(?:do not|don't|never|without)\b.{0,30}\b(?:drop|remove|delete|impute|fill)\b|(?:不要|不得|禁止).{0,12}(?:删除|丢弃|填补|插补)", text)
        missing = re.search(r"\b(?:missing|null|nan|incomplete)\b|缺失|空值", text)
        action = (r"\b(?:drop|remove|delete|exclude)\b|删除|丢弃|剔除" if policy == "drop"
                  else r"\b(?:impute|fill|replace)\b|填补|填充|插补")
        if negative or not missing or not re.search(action, text):
            params.pop("missing_policy", None)
            from flowagent.utils.audit import audit
            audit("unrequested_missing_policy_removed", proposed_policy=policy)
        return params

    @staticmethod
    def _top_extreme_row_binding(intent, dependencies, execution_plan):
        if (len(dependencies) != 1
                or not re.search(r"\b(?:top|first)\s+row\b", intent, re.I)
                or not re.search(r"\b(?:maximum|minimum|highest|lowest)\b", intent, re.I)):
            return None
        parent = next((node for node in execution_plan if node.get("step_id") == dependencies[0]), None)
        if not parent or parent.get("operator_name") != "sort_by":
            return None
        params = parent.get("suggested_params", {})
        columns = params.get("sort_cols")
        ascending = params.get("ascending")
        if not isinstance(columns, list) or len(columns) != 1 or not isinstance(ascending, bool):
            return None
        expects_lowest = bool(re.search(r"\b(?:minimum|lowest)\b", intent, re.I))
        if ascending != expects_lowest:
            return None
        return {"sort_col": columns[0], "k": 1, "ascending": ascending}

    @staticmethod
    def _preserve_model_target_in_projection(plan):
        """沿确定的单输入转换链保留模型目标列，避免特征投影误删标签。"""
        by_id = {node.get("step_id"): node for node in plan}
        for node in plan:
            if node.get("operator_name") != "simple_regression":
                continue
            target = node.get("suggested_params", {}).get("target")
            if not isinstance(target, str) or not target:
                continue
            chain, current = [], node
            while len(current.get("dependencies", [])) == 1:
                current = by_id.get(current["dependencies"][0])
                if not current:
                    break
                chain.append(current)
                if current.get("operator_name") == "select_columns":
                    available = current.get("input_artifact_state", {}).get("available_fields", [])
                    fields = current.get("suggested_params", {}).get("fields")
                    if target in available and isinstance(fields, list) and target not in fields:
                        fields.append(target)
                        for item in chain:
                            for key in ("predicted_state", "output_artifact_state"):
                                state = item.get(key, {})
                                if isinstance(state.get("available_fields"), list) and target not in state["available_fields"]:
                                    state["available_fields"].append(target)
                        from flowagent.utils.audit import audit
                        audit("model_target_projection_repair", target=target, step_id=current.get("step_id"))
                    break
                if current.get("operator_name") not in {"cast_column_types"}:
                    break

    def _batch_eligible(self, step, table_schema, forced_bindings):
        if step.get("step_id") in forced_bindings or step.get("deterministic_input_binding"):
            return False
        if getattr(self, "card_grounded_only", False):
            return True
        intent = str(step.get("intent", ""))
        if not step.get("dependencies") and step.get("category") == "table_query" and (
                step.get("source_name") or re.search(r"\b(?:bind|load|read)\b", intent, re.I)):
            return False
        columns = list(dict.fromkeys(list(step.get("required_fields", []))
                                    + self._extract_columns_from_text(intent, table_schema)))
        name, _ = self._deterministic_intent_selection(intent, columns)
        return not bool(name and self._operator_semantic_compatible(name, intent)[0])

    def _prepare_query_batch(self, steps, table_schema, forced_bindings):
        intents = list(dict.fromkeys(str(step.get("capability") or step.get("intent", "")) for step in steps
                                    if self._batch_eligible(step, table_schema, forced_bindings)))
        if not intents:
            return
        self._query_embedding_attempted.update(intents)
        try:
            vectors = np.asarray(self.llm_caller.embed(intents), dtype=float)
            if vectors.ndim != 2 or len(vectors) != len(intents) or not vectors.shape[1] or not np.isfinite(vectors).all():
                raise ValueError("Invalid query embedding batch")
            self._query_vectors.update(zip(intents, vectors))
            from flowagent.utils.audit import audit
            audit("operator_query_batch", steps=len(intents), embedding_calls=1)
        except Exception as exc:
            logger.warning(f"[OperatorSelector] Query batch unavailable; using heuristic recall: {exc}")

    def _resolve_batch(self, steps, table_context, table_schema, forced_bindings, execution_plan):
        """Batch independent Top-K decisions; authoritative state checks stay in the loop.

        Like DataFlowDSL, retrieve all unresolved intents together. Selection and
        grounding share one response here to preserve the existing one-call API.
        Malformed or omitted rows alone fall back to the legacy per-step resolver.
        Explicit NO_MATCH is retained and never retried as a malformed response.
        """
        from flowagent.prompts.batch_operator_selection import BATCH_OPERATOR_SELECTION_TEMPLATE
        from flowagent.core.table_summary import input_context
        from flowagent.utils.audit import audit
        items = []
        for step in steps:
            if not self._batch_eligible(step, table_schema, forced_bindings):
                continue
            intent = str(step.get("intent", ""))
            category = step.get("category", "")
            candidates = self._build_soft_candidate_pool(step.get("capability") or intent, step.get("category_hints") or [category])
            names = list(candidates)
            if names:
                items.append({**{key: step[key] for key in ("step_id", "intent", "category",
                    "dependencies", "required_fields", "produced_fields") if key in step},
                    "candidate_names": names,
                    "table_context": input_context(step, table_schema, execution_plan),
                    "bound_upstream": (self._binding_context(step, table_schema, execution_plan,
                        compact=getattr(self, "compact_binding", False))
                        if getattr(self, "card_grounded_only", False) else
                        self._build_upstream_state_context(step.get("dependencies", []), execution_plan))})
        resolved = {}
        for offset in range(0, len(items), 8):
            batch = items[offset:offset + 8]
            allowed = {str(item["step_id"]): set(item["candidate_names"]) for item in batch}
            names = set().union(*allowed.values())
            signatures = format_operator_signatures({name: self.all_operators[name] for name in sorted(names)})
            card_only = getattr(self, "card_grounded_only", False)
            prompt = BATCH_OPERATOR_SELECTION_TEMPLATE.format(table_context=("Use each step\'s own current table_context." if card_only else table_context),
                steps=json.dumps({"batch": batch, "dependency_contracts": [{k: v for k, v in s.items() if k in ("step_id", "dependencies")} for s in steps if s["step_id"] in {item["step_id"] for item in batch}]}, ensure_ascii=False, default=str),
                signatures=signatures, binding_fields=_BINDING_FIELDS if card_only else "",
                binding_rules=ARTIFACT_BINDING_RULES if card_only else "")
            rejected = []
            try:
                parsed = self._parse_selection_response(self.llm_caller.call(prompt)) or {}
                rows = parsed.get("selections", [])
                if not isinstance(rows, list):
                    rows = []
                grouped = {}
                for row in rows:
                    if isinstance(row, dict):
                        grouped.setdefault(str(row.get("step_id")), []).append(row)
                for sid, candidates in allowed.items():
                    values = grouped.get(sid, [])
                    if len(values) != 1:
                        rejected.append(sid)
                        continue
                    row = values[0]
                    if "operator_name" not in row or (row["operator_name"] is not None and row["operator_name"] not in candidates):
                        rejected.append(sid)
                        continue
                    if not isinstance(row.get("suggested_params", {}), dict):
                        rejected.append(sid)
                        continue
                    resolved[sid] = row
                revisions = parsed.get("plan_revisions", [])
                if isinstance(revisions, list):
                    self.last_plan_revisions.extend(x for x in revisions if isinstance(x, dict))
            except Exception as exc:
                logger.warning(f"[OperatorSelector] Batch resolution failed; bounded per-step fallback: {exc}")
                rejected = list(allowed)
            audit("operator_selection_batch", step_ids=list(allowed), resolved_step_ids=[sid for sid in allowed if sid in resolved],
                  fallback_step_ids=rejected, llm_calls=1, batch_limit=8)
        self.last_batch_bindings.update(resolved)
        return resolved

    def reconcile_batch_plan(self, plan_steps, execution_plan, goal, required_output_fields=()):
        """审查批量模型提出的覆盖建议，返回修订后的步骤和可复用绑定。"""
        from copy import deepcopy
        steps = deepcopy(plan_steps)
        by_id = {str(s.get("step_id")): s for s in steps}
        accepted = []
        bindings = {int(n["step_id"]): {"operator_name": n["operator_name"],
                    "suggested_params": dict(n.get("suggested_params", {}))}
                    for n in execution_plan}
        for sid, row in self.last_batch_bindings.items():
            if row.get("operator_name") and sid in by_id:
                bindings.setdefault(int(sid), {"operator_name": row["operator_name"],
                    "suggested_params": dict(row.get("suggested_params", {}))})
        for revision in self.last_plan_revisions:
            anchor = str(revision.get("anchor_step_id", ""))
            selection_step = str(revision.get("selection_step_id", anchor))
            name = revision.get("operator_name")
            selected = self.last_batch_bindings.get(selection_step, {})
            card = self.all_operators.get(name, {}).get("card", {})
            capabilities = card.get("plan_rewrite_capabilities", {})
            covered = revision.get("covered_steps", [])
            if (name != selected.get("operator_name") or not isinstance(covered, list)
                    or len(covered) < 2 or not isinstance(capabilities, dict)):
                continue
            if anchor in by_id and all(str(item.get("step_id")) != anchor for item in covered if isinstance(item, dict)):
                matches = [kind for kind, pattern in capabilities.items()
                           if re.search(pattern, str(by_id[anchor].get("intent", "")))]
                if len(matches) == 1:
                    covered = [{"step_id": int(anchor), "capability": matches[0]}, *covered]
            if not all(isinstance(item, dict) for item in covered):
                continue
            ids = list(dict.fromkeys(str(item.get("step_id")) for item in covered))
            if len(ids) < 2 or ids[0] != anchor or selection_step not in ids or any(i not in by_id for i in ids):
                continue
            if len({item.get("capability") for item in covered}) != len(covered):
                continue
            if any(item.get("capability") not in capabilities or not re.search(
                    capabilities[item["capability"]], str(by_id[str(item["step_id"])].get("intent", "")))
                   for item in covered):
                continue
            # 只收缩单链；中间节点一旦被其他分支消费，保持原计划。
            if any([str(x) for x in by_id[ids[i]].get("dependencies", [])] != [ids[i-1]]
                   for i in range(1, len(ids))):
                continue
            if any(any(str(dep) in ids[:-1] for dep in s.get("dependencies", []))
                   for s in steps if str(s.get("step_id")) not in ids):
                continue
            params = revision.get("suggested_params", {})
            if not isinstance(params, dict):
                continue
            params = dict(params)
            # DataFrame 端口由依赖图绑定，不能信任模型杜撰的输入变量名。
            ports = {p.get("name") for p in card.get("input_ports", []) if isinstance(p, dict)}
            for port in ports:
                params.pop(port, None)
            valid_params = {p.get("name") for p in card.get("parameters", []) if isinstance(p, dict)}
            if set(params) - valid_params:
                continue
            task = str(params.get("task", "regression"))
            output = card.get("plan_rewrite_outputs", {}).get(task, [])
            if not output or not params.get("target") or not isinstance(params.get("features"), list):
                continue
            # 编码被覆盖时，算子应接收真实类别列，而不是尚未生成的哑变量。
            anchor_node = next((n for n in execution_plan if str(n.get("step_id")) == anchor), None)
            available = (anchor_node or {}).get("input_artifact_state", {}).get("available_fields", [])
            if available:
                grounded = []
                encode_intent = " ".join(str(by_id[str(item["step_id"])].get("intent", "")) for item in covered
                                         if item.get("capability") == "encode_features")
                for field in params["features"]:
                    if field in available:
                        grounded.append(field)
                        continue
                    sources = [c for c in available if str(field).startswith(str(c) + "_")
                               and _mentions_column(encode_intent, c)]
                    if len(sources) != 1:
                        grounded = []
                        break
                    grounded.append(sources[0])
                if not grounded or params["target"] not in available:
                    continue
                params["features"] = list(dict.fromkeys(grounded))
            if not params["features"] or params["target"] in params["features"]:
                continue
            if re.search(r"\baccuracy\b", goal, re.I) and "prediction_accuracy" not in output:
                continue
            size = params.get("test_size", 0.2)
            if not isinstance(size, (int, float)) or isinstance(size, bool) or not 0 < size < 1:
                continue
            test_percent = re.search(r"(?:test(?:ing)?(?:\s+set)?)[^\d%]{0,20}(\d+(?:\.\d+)?)\s*%", goal, re.I)
            if test_percent and abs(float(test_percent.group(1))/100 - size) > 1e-9:
                continue
            seed = re.search(r"random_state\s*(?:=|is set to|to)\s*(\d+)", goal, re.I)
            if seed and params.get("random_state", 42) != int(seed.group(1)):
                continue
            if re.search(r"\blinear\s+regression\b", goal, re.I) and params.get("model") != "linear":
                continue
            if re.search(r"one[- ]hot", goal, re.I) and params.get("encoding") != "onehot" and not params.get("one_hot_columns"):
                continue
            # 不能伪造外部要求的中间结果；输出字段按卡片声明。
            from flowagent.core.operator_cards.field_contracts import metric_key
            if required_output_fields and any(metric_key(f) not in {metric_key(o) for o in output} for f in required_output_fields):
                continue
            anchor_step = by_id[anchor]
            anchor_step.update(intent="; ".join(str(by_id[i].get("intent", "")) for i in ids),
                required_fields=list(dict.fromkeys(params["features"] + [params["target"]])),
                produced_fields=list(output), preserves_input_fields=False,
                expected_output=str(by_id[ids[-1]].get("expected_output", "")),
                covered_step_ids=[int(i) for i in ids])
            for step in steps:
                if str(step.get("step_id")) not in ids:
                    step["dependencies"] = list(dict.fromkeys(int(anchor) if str(d) == ids[-1] else d for d in step.get("dependencies", [])))
            steps = [s for s in steps if str(s.get("step_id")) not in ids[1:]]
            for sid in ids:
                bindings.pop(int(sid), None)
            bindings[int(anchor)] = {"operator_name": name, "suggested_params": dict(params)}
            accepted.append({"anchor_step_id": int(anchor), "covered_steps": [int(i) for i in ids],
                             "selection_step_id": int(selection_step), "operator_name": name,
                             "reason": revision.get("reason", "")})
            break
        steps, covered = self._remove_redundant_correlation_interpretation(steps, execution_plan, goal)
        if covered:
            accepted.append(covered)
            bindings.pop(covered["removed_step_id"], None)
        return steps, bindings, accepted

    @staticmethod
    def _remove_redundant_correlation_interpretation(steps, execution_plan, goal):
        """仅在题目规则与前一相关检验的完整输出一致时，删除重复解释步骤。"""
        nodes = {node.get("step_id"): node for node in execution_plan}
        # 必须明确指定 p 阈值和绝对相关系数阈值；没有证据时保留原计划。
        p_limit = re.search(r"\bp\s*<\s*(0?\.\d+)", goal, re.I)
        r_limit = re.search(r"(?:\|r\||abs\s*\(\s*r\s*\))\s*(?:≥|>=)\s*(0?\.\d+)", goal, re.I)
        if not p_limit or not r_limit or not re.search(r"nonlinear|非线性", goal, re.I):
            return steps, None
        for step in steps:
            deps = step.get("dependencies", [])
            if len(deps) != 1 or not re.search(r"(?:relationship|关系).*(?:type|类型)|(?:type|类型).*(?:relationship|关系)", str(step.get("intent", "")), re.I):
                continue
            parent = nodes.get(deps[0], {})
            child = nodes.get(step.get("step_id"), {})
            params = parent.get("suggested_params", {})
            alpha = params.get("alpha", 0.05)
            threshold = params.get("relationship_threshold", 0.5)
            if (parent.get("operator_name") != "hypothesis_test" or child.get("operator_name") != "hypothesis_test"
                    or params.get("test") not in {"pearson", "spearman"}
                    or isinstance(alpha, bool) or not isinstance(alpha, (int, float))
                    or isinstance(threshold, bool) or not isinstance(threshold, (int, float))
                    or alpha != float(p_limit.group(1)) or threshold != float(r_limit.group(1))):
                continue
            old_id, parent_id = step["step_id"], deps[0]
            for other in steps:
                if other is not step:
                    other["dependencies"] = list(dict.fromkeys(parent_id if dep == old_id else dep for dep in other.get("dependencies", [])))
            steps = [other for other in steps if other is not step]
            return steps, {"anchor_step_id": parent_id, "removed_step_id": old_id,
                           "operator_name": "hypothesis_test", "reason": "correlation operator already produces relationship_type under the stated thresholds"}
        return steps, None

    @staticmethod
    def _schema_fields(
        table_schema: Dict,
        source_name: str = "",
    ) -> tuple[str, ...]:
        fields: List[str] = []
        normalized_source = source_name.replace("\\", "/").lower()
        source_basename = normalized_source.rsplit("/", 1)[-1]
        for table_id, schema in table_schema.items():
            normalized_id = str(table_id).replace("\\", "/").lower()
            if normalized_source and not (
                normalized_id == normalized_source
                or normalized_id.endswith("/" + normalized_source)
                or normalized_id.rsplit("/", 1)[-1] == source_basename
            ):
                continue
            if not isinstance(schema, dict):
                continue
            columns = schema.get("columns", [])
            if isinstance(columns, dict):
                columns = list(columns)
            if isinstance(columns, list):
                fields.extend(str(value) for value in columns)
        return tuple(dict.fromkeys(fields))

    @staticmethod
    def _schema_dtypes(
        table_schema: Dict,
        source_name: str = "",
    ) -> Dict[str, str]:
        normalized_source = source_name.replace("\\", "/").lower()
        source_basename = normalized_source.rsplit("/", 1)[-1]
        for table_id, schema in table_schema.items():
            normalized_id = str(table_id).replace("\\", "/").lower()
            if normalized_source and not (
                normalized_id == normalized_source
                or normalized_id.endswith("/" + normalized_source)
                or normalized_id.rsplit("/", 1)[-1] == source_basename
                or normalized_id.rsplit("/", 1)[-1] == source_basename
            ):
                continue
            if isinstance(schema, dict) and isinstance(schema.get("dtypes"), dict):
                return {str(k): str(v) for k, v in schema["dtypes"].items()}
        return {}

    def _build_input_artifact_state(
        self,
        dependencies: List[int],
        execution_plan: List[Dict],
        table_schema: Dict,
        source_name: str = "",
    ) -> ArtifactState:
        if not dependencies:
            return ArtifactState(
                name=source_name or "contract_input",
                available_fields=self._schema_fields(table_schema, source_name),
                dtypes=self._schema_dtypes(table_schema, source_name),
                provenance=(f"contract.{source_name}" if source_name else "contract",),
                state_source="declared",
                observation_scope="contract",
                runtime_ref=f"contract.{source_name}" if source_name else "contract",
            )
        by_step = {item.get("step_id"): item for item in execution_plan}
        fields: List[str] = []
        provenance: List[str] = []
        grain: List[str] = []
        keys: List[str] = []
        dtypes: Dict[str, str] = {}
        conflicting_types = set()
        for dependency in dependencies:
            raw_state = by_step.get(dependency, {}).get("output_artifact_state", {})
            for field, dtype in raw_state.get("dtypes", {}).items():
                if field in dtypes and dtypes[field] != dtype:
                    conflicting_types.add(field)
                else:
                    dtypes[field] = dtype
            fields.extend(str(value) for value in raw_state.get("available_fields", []))
            grain.extend(str(value) for value in raw_state.get("grain", []))
            keys.extend(str(value) for value in raw_state.get("keys", []))
            provenance.append(f"C{dependency}")
        return ArtifactState(
            name="capability_input",
            available_fields=tuple(dict.fromkeys(fields)),
            dtypes={field: dtype for field, dtype in dtypes.items()
                    if field in fields and field not in conflicting_types},
            grain=tuple(dict.fromkeys(grain)),
            keys=tuple(dict.fromkeys(keys)),
            provenance=tuple(provenance),
            state_source="predicted",
            observation_scope="dependency_union",
        )

    @staticmethod
    def _ground_semantic_output_parameters(
        step: Dict[str, Any],
        input_state: ArtifactState,
        operator_card: Dict[str, Any],
        suggested_params: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Bind semantic output fields to operator output-name parameters.

        CapabilityNode.produced_fields is the local interface contract.  When a
        registered operator exposes a single string parameter whose role is to
        name a newly produced column/field, that contract is authoritative over
        an operator default such as ``new_col="total"``.

        The rule is schema-driven and benchmark-agnostic:
        - only fields not already present in the input artifact are candidates;
        - only an unambiguous single produced field is bound;
        - only output-name parameters declared by the operator card are touched;
        - an explicit non-default parameter is never overwritten.
        """
        produced = [
            str(value)
            for value in step.get("produced_fields", [])
            if str(value) and str(value) not in set(input_state.available_fields)
        ]
        produced = list(dict.fromkeys(produced))
        if len(produced) != 1:
            return dict(suggested_params)

        target = produced[0]
        params = dict(suggested_params)
        schema = operator_card.get(
            "parameter_schema", operator_card.get("parameters", [])
        )
        if not isinstance(schema, list):
            return params

        canonical_names = {
            "new_col",
            "into",
            "output_col",
            "output_column",
            "result_col",
            "result_column",
            "target_col",
            "target_column",
            "output_name",
        }

        candidates: list[dict[str, Any]] = []
        for raw in schema:
            if not isinstance(raw, dict):
                continue
            name = str(raw.get("name") or "")
            description = str(raw.get("description") or "").lower()
            declared_type = str(raw.get("type") or "").lower()
            semantic_name = name in canonical_names
            semantic_description = (
                ("name" in description or "called" in description)
                and ("column" in description or "field" in description)
            )
            if (
                name
                and declared_type in {"", "str", "string"}
                and (semantic_name or semantic_description)
            ):
                candidates.append(raw)

        if len(candidates) != 1:
            return params

        parameter = candidates[0]
        name = str(parameter["name"])
        current = params.get(name)
        default = parameter.get("default")

        # Missing values and registry defaults are placeholders, not semantic
        # commitments.  Preserve any non-default value already grounded.
        if current in (None, "") or current == default:
            params[name] = target
        return params

    from flowagent.core.table_summary import propagate_artifact_state as _propagate_artifact_state, _output_dtypes
    _propagate_artifact_state = staticmethod(_propagate_artifact_state)
    _output_dtypes = staticmethod(_output_dtypes)

    def _build_soft_candidate_pool(
        self,
        intent: str,
        category_hints: List[str],
        global_top_k: int = 8,
        category_top_k: int = 8,
    ) -> Dict[str, Dict]:
        """Merge global Top-K and combined-category Top-K without a second cutoff."""
        global_candidates = {
            name: data
            for name, data in self.all_operators.items()
            if name != "load_table"
        }
        ranked = self._rank_candidates(intent, "", global_candidates)
        category_rank = [
            name for name in ranked
            if global_candidates[name]["card"].get("category") in category_hints
        ]
        names = dict.fromkeys(ranked[:global_top_k] + category_rank[:category_top_k])
        return {name: global_candidates[name] for name in names}

    def _operator_semantic_compatible(
        self,
        op_name: str,
        intent: str,
    ) -> tuple[bool, str]:
        """Reject explicit method mismatches before parameter grounding."""
        if getattr(self, "card_grounded_only", False):
            return True, ""
        text = intent.lower()
        card = self.all_operators.get(op_name, {}).get("card", {})
        capability_text = " ".join(
            [
                op_name,
                str(card.get("description", "")),
                " ".join(str(value) for value in card.get("tags", [])),
            ]
        ).lower()
        if (re.search(r'\b(?:highest|lowest|maximum|minimum|largest|smallest|top|bottom)\b|最多|最少|最大|最小', text)
                and re.search(r'\b(?:select|extract|keep)\b.*\bcolumns?\b|选择列|提取列', capability_text)
                and not re.search(r'\b(?:rank|sort|largest|smallest|maximum|minimum|top|bottom)\b|排序|最大|最小', capability_text)):
            return False, 'analytical_goal_mismatch: column projection cannot select an extreme row'
        if "anderson" in text and "anderson" not in capability_text:
            return False, "required_method_mismatch: Anderson-Darling is not implemented"
        if any(token in text for token in ["shapiro-wilk", "shapiro wilk"]):
            if "shapiro" not in capability_text:
                return False, "required_method_mismatch: Shapiro-Wilk is not implemented"
        if any(token in text for token in ["independent sample t-test", "independent t-test"]):
            if "ttest" not in capability_text and "t-test" not in capability_text:
                return False, "analytical_goal_mismatch: independent t-test is not implemented"
        return True, ""

    def _diagnose_no_match(
        self,
        intent: str,
        category_hints: List[str],
        retrieved_candidates: List[str],
    ) -> tuple[str, Dict[str, Any]]:
        """Exhaustively audit registered cards before declaring a true gap."""
        semantic_matches: List[str] = []
        rejected: Dict[str, str] = {}
        primary = category_hints[0] if category_hints else ""
        for name in self.all_operators:
            if name == "load_table":
                continue
            compatible, reason = self._operator_semantic_compatible(name, intent)
            if not compatible:
                rejected[name] = reason
                continue
            score = self._heuristic_score(intent, primary, name)
            card = self.all_operators[name].get("card", {})
            description = str(card.get("description", "")).lower()
            intent_terms = {
                term
                for term in re.findall(r"[a-z][a-z0-9_-]{3,}", intent.lower())
                if term not in {"with", "from", "that", "this", "then", "using", "calculate"}
            }
            overlap = sum(term in description for term in intent_terms)
            if score >= 3 or overlap >= 2:
                semantic_matches.append(name)

        retrieved = set(retrieved_candidates)
        missed = [name for name in semantic_matches if name not in retrieved]
        if missed:
            diagnostic = "retrieval_miss"
        elif semantic_matches:
            diagnostic = "grounding_failure"
        else:
            diagnostic = "true_capability_gap"
        return diagnostic, {
            "audit_scope": "all_registered_cards",
            "registered_count": len(self.all_operators),
            "semantic_matches": semantic_matches,
            "missed_by_retrieval": missed,
            "explicit_method_rejections": rejected,
        }

    def _build_candidate_pool(self, intent: str, category: str, strict_candidates: Dict[str, Dict]) -> Dict[str, Dict]:
        if not strict_candidates:
            return self._expand_candidate_pool(intent, category, {})

        strict_scores = {
            name: self._heuristic_score(intent, category, name)
            for name in strict_candidates
        }
        best_strict_score = max(strict_scores.values()) if strict_scores else -999

        if not self._should_expand_candidate_pool(intent, category, strict_scores, best_strict_score):
            return strict_candidates

        return self._expand_candidate_pool(intent, category, strict_candidates)

    def _deterministic_intent_selection(
        self,
        intent: str,
        target_columns: List[str],
    ) -> tuple[Optional[str], Dict[str, Any]]:
        """Route unambiguous atomic intents without asking the LLM to reinterpret them."""
        text = f" {intent.lower()} "
        # The shared prompts are bilingual. Route canonical statistical methods
        # equally in either language instead of falling back to a similar sum.
        for source, target in {
            "均值": " mean ", "平均": " average ", "标准差": " standard deviation ",
            "偏度": " skewness ", "峰度": " kurtosis ", "每个": " for each ",
            "分组": " group by ", "皮尔逊": " pearson ", "相关系数": " correlation coefficient ",
            "正态性": " normality ", "正态分布": " normal distribution ",
            "删除缺失": " drop missing ", "去除缺失": " drop missing ",
        }.items():
            if source in intent:
                text += target

        def available(name: str) -> bool:
            return name in self.all_operators

        if (available("numeric_interval_decision") and re.search(r"signific|显著", text)
                and re.match(r"\s*(?:determine|assess|evaluate|check|compute|calculate|判断|判定)", intent, re.I)):
            evidence = [col for col in target_columns if re.sub(r"[^a-z]", "", str(col).lower()) == "pvalue"]
            alpha = re.search(r"(?:alpha|significance\s+level|显著性水平)\D{0,30}(0\.\d+)", text)
            if len(evidence) == 1 and alpha:
                return "numeric_interval_decision", {"col": evidence[0], "lower": -1.0,
                    "upper": float(alpha.group(1)), "new_col": "is_significant", "true_label": "yes", "false_label": "no"}

        if (available("one_hot_encode") and re.search(r"one[- ]?hot.*encod|encod.*one[- ]?hot", text)
                and not re.search(r"\b(?:train|fit)\b.*\b(?:model|regression)\b|训练.*(?:模型|回归)", text, re.I)):
            columns = [col for col in target_columns if _mentions_column(intent, col)]
            if columns:
                return "one_hot_encode", {"columns": columns}
        if available("mark_train_test_split") and re.match(r"\s*split\b", intent, re.I):
            ratio = re.search(r"(\d+)\s*[-/]\s*(\d+)", text)
            test_percent = re.search(r"test(?:ing)?\s*(?:set)?\s*\(?\s*(\d+(?:\.\d+)?)\s*%", text)
            seed = re.search(r"(?:random[_ -]?(?:state|seed)|seed)\D{0,40}(\d+)", text)
            params = {"random_state": int(seed.group(1)) if seed else 42}
            if ratio and sum(map(float, ratio.groups())) == 100:
                params["test_size"] = float(ratio.group(2)) / 100
            elif test_percent:
                params["test_size"] = float(test_percent.group(1)) / 100
            else:
                return None, {}  # model must ground an unspecified ratio
            return "mark_train_test_split", params

        if (available("detect_outliers_iqr") and re.search(r"\biqr\b|interquartile", text)
                and re.search(r"detect|identify|flag|mark|quartile|\bq1\b|\bq3\b", text)
                and not re.search(r"remove|exclude|filter", text)):
            measures = [col for col in target_columns if str(col).lower() not in {"country", "year", "id"}]
            if len(measures) == 1:
                params = {"col": measures[0]}
                groups = [col for col in target_columns if re.search(rf"\b(?:per|by|each)\s+{re.escape(str(col))}\b", text, re.I)]
                if groups:
                    params["group_cols"] = groups
                return "detect_outliers_iqr", params

        if available("numeric_interval_decision") and re.search(r"normal|正态", text):
            evidence = [col for col in target_columns if "skew" in str(col).lower()]
            interval = re.search(r"[\[(]\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*[\])]", text)
            if len(evidence) == 1 and interval:
                return "numeric_interval_decision", {"col": evidence[0], "lower": float(interval.group(1)),
                    "upper": float(interval.group(2)), "inclusive": "[" in interval.group(0)}
        # A compound metric or a threshold decision is not an atomic mean/skew.
        if re.search(r"regression|\b(?:mse|rmse)\b|mean squared error|均方误差", text):
            return None, {}
        if ("skew" in text or "偏度" in text) and re.search(r"normal|distribution|正态|判断|判定", text):
            return None, {}

        # A named pairwise coefficient is scalar evidence, not a wide matrix.
        if available("hypothesis_test") and "correlation" in text and "matrix" not in text:
            mentioned = [col for col in target_columns if _mentions_column(intent, col)]
            if len(mentioned) == 2 and re.match(r"\s*(?:calculate|compute|estimate|计算|求)", intent, re.I):
                method = next((method for method in ("pearson", "spearman") if method in text), None)
                if method:
                    return "hypothesis_test", {"test": method, "col": mentioned[0], "col2": mentioned[1]}

        if available("missing_value_summary") and re.search(r"missing.*percent|percent.*missing|缺失.*百分|百分.*缺失", text):
            return "missing_value_summary", {"columns": list(dict.fromkeys(target_columns))}

        if available("parse_numeric_columns") and re.search(r"convert|cast|parse|extract|转换|提取", text) and re.search(r"numeric|int64|integer|数值|整数", text):
            mentioned = [col for col in target_columns if _mentions_column(intent, col)]
            return "parse_numeric_columns", {"columns": list(dict.fromkeys(mentioned or target_columns)),
                "dtype": "Int64" if re.search(r"int64|integer|整数", text) else "float"}

        # Mentioning the downstream test does not make a column projection a test.
        projection = re.match(r"^\s*(?:select|extract|keep|选择|选取|提取|保留)(?:\b|(?=[\u4e00-\u9fff\s]))", intent, re.I)
        if projection and target_columns and available("select_columns"):
            if not re.search(r"\b(?:rows?|top|largest|smallest)\b|数据行|前\d|最大|最小", intent, re.I):
                mentioned = [col for col in target_columns if _mentions_column(intent, col)]
                return "select_columns", {"fields": list(dict.fromkeys(mentioned or target_columns))}

        if available("bucketize_numeric_column"):
            bucket_params = self._extract_bucketize_params(intent, target_columns)
            if bucket_params:
                return "bucketize_numeric_column", bucket_params

        if available("drop_missing_rows") and any(token in text for token in ["missing", "null", "listwise"]):
            if any(token in text for token in ["remove", "drop", "delete", "handle", "ignore", "exclude", "filter out"]):
                mentioned = [col for col in target_columns if _mentions_column(intent, col)]
                params = {"columns": mentioned or target_columns} if target_columns else {}
                return "drop_missing_rows", params

        if available("fill_missing_values") and any(
            token in text for token in ["fill missing", "impute", "replace missing"]
        ):
            strategy = next(
                (name for name in ("mean", "median", "mode") if name in text),
                "mean",
            )
            params = {"strategy": strategy}
            if target_columns:
                params["columns"] = target_columns
            return "fill_missing_values", params

        if (available("filter_outliers_iqr") and any(token in text for token in ["interquartile", " iqr "])
                and any(token in text for token in ["remove", "filter", "exclude", "删除", "去除"])):
            params: Dict[str, Any] = {"multiplier": 1.5, "drop_missing": True}
            if target_columns:
                measures = [col for col in target_columns if str(col).lower() not in {"country", "year", "id"}]
                params["col"] = measures[0] if measures else target_columns[0]
                groups = [col for col in target_columns if re.search(rf"\b(?:per|by|each)\s+{re.escape(str(col))}\b", text, re.I)]
                if groups:
                    params["group_cols"] = groups
            return "filter_outliers_iqr", params

        if available("exclude_rows_by_keys"):
            consumes_exclusions = bool(
                re.search(r"\b(?:exclude|remove|anti[- ]?join)\b", text)
                and any(token in text for token in ["artifact", "exclusions", "identified", "detected"])
            )
            if consumes_exclusions:
                key_candidates = [
                    column
                    for column in target_columns
                    if str(column).lower() == "year"
                    or str(column).lower().endswith("_id")
                    or str(column).lower() == "id"
                ]
                keys = key_candidates or target_columns[:1]
                if keys:
                    return "exclude_rows_by_keys", {"keys": keys}

        # The detector already returns only rows above the threshold.  A later
        # capability that merely names/identifies their keys is a projection,
        # not a second detection pass over Year or another identifier.
        if (
            available("select_columns")
            and any(token in text for token in ["identify", "list", "which"])
            and any(token in text for token in ["z-score", "z score", "zscore"])
            and any(
                "zscore" in str(column).lower().replace("_", "")
                or "outlier" in str(column).lower()
                for column in target_columns
            )
        ):
            projected = list(dict.fromkeys(target_columns))
            if projected:
                return "select_columns", {"fields": projected}

        if available("detect_outliers_zscore") and any(token in text for token in ["z-score", "z score", "zscore"]):
            if any(token in text for token in ["detect", "outlier", "threshold"]):
                params = {"threshold": self._extract_numeric_threshold(text, default=3.0)}
                if target_columns:
                    explicit = [
                        column
                        for column in target_columns
                        if re.search(
                            rf"(?<![A-Za-z0-9_]){re.escape(str(column))}(?![A-Za-z0-9_])",
                            intent,
                            flags=re.I,
                        )
                        and str(column).lower() not in {"year", "zscore", "z_score", "is_outlier"}
                    ]
                    params["col"] = explicit[-1] if explicit else target_columns[0]
                return "detect_outliers_zscore", params

        # Once an upstream capability has materialized ``is_outlier``, a
        # downstream "identify/list ... outliers" capability must consume that
        # evidence instead of running the detector again on an identifier such
        # as Year.
        if available("filter_rows") and "is_outlier" in target_columns:
            if any(token in text for token in ["identify", "list", "where", "which"]):
                return "filter_rows", {"condition": "is_outlier == True"}

        if available("count_within_standard_deviation"):
            within_std = bool(
                re.search(r"\bwithin\b.*\bstandard deviation", text)
                or re.search(r"\bmean\b.*[+-].*\bstandard deviation", text)
            )
            asks_count = bool(
                re.search(r"\bcount\b", text)
                or re.search(r"\bhow many\b|\bnumber of\b", text)
            )
            if within_std and asks_count and target_columns:
                explicitly_mentioned = [
                    column
                    for column in target_columns
                    if re.search(
                        rf"(?<![A-Za-z0-9_]){re.escape(str(column))}(?![A-Za-z0-9_])",
                        intent,
                        flags=re.I,
                    )
                ]
                statistic_column = explicitly_mentioned[-1] if explicitly_mentioned else target_columns[-1]
                deviation_match = re.search(r"(?:within|plus or minus|[+-])\s*(\d+(?:\.\d+)?)?\s*standard deviation", text)
                deviations = float(deviation_match.group(1)) if deviation_match and deviation_match.group(1) else 1.0
                return "count_within_standard_deviation", {
                    "col": statistic_column,
                    "deviations": deviations,
                    "inclusive": True,
                    "new_col": "count",
                }

        count_action = bool(
            re.search(r"\bcount\b.*\b(outliers?|rows?)\b", text)
            or re.search(r"\b(number of|how many)\b.*\b(outliers?|rows?)\b", text)
        )
        answer_only = (bool(re.match(r"\s*(?:generate|format|output|respond|report|return)\b", intent, re.I))
                       and not re.search(r"\b(?:calculate|compute|aggregate|derive)\b|(?:^|\band\b|\bthen\b)\s*group\s+by\b", intent, re.I))
        if available("select_columns") and target_columns:
            if re.search(
                r"\b(?:select|keep|project|extract)\b.*\b(?:column|field|percentage|values?)\b",
                text,
            ):
                return "select_columns", {"fields": list(dict.fromkeys(target_columns))}
            if re.match(r"^\s*extract\b", intent, re.I) and not any(
                token in text for token in ["pattern", "substring", "token", "regex", " from text"]
            ):
                return "select_columns", {"fields": list(dict.fromkeys(target_columns))}

        if (
            available("round_numeric_values")
            and "round" in text
            and re.search(
                r"^\s*round",
                intent,
                re.I,
            )
        ):
            if any(token in text for token in ["mean", "standard deviation", " std", "measure", "decimal"]):
                decimals_match = re.search(r"(?:round(?:ed)?(?:\s+up)?\s+to)\s+(\d+)", text)
                decimals = int(decimals_match.group(1)) if decimals_match else int(
                    self._extract_numeric_threshold(text, default=2.0)
                )
                return "round_numeric_values", {"decimals": decimals}
        if (
            available("answer_value")
            and answer_only
            and "correlation" in text
            and target_columns
        ):
            return "answer_value", {"col": target_columns[-1], "row_index": 0}

        if (
            available("generate_text_answer")
            and answer_only
            and any(token in text for token in ["for each", "each group", "age group", "grouped"])
        ):
            return "generate_text_answer", {"question": intent, "max_rows": 20}

        grouped_intent = _grouping_requested(intent)
        if available("descriptive_stats") and not grouped_intent and not answer_only:
            requested_stats: List[str] = []
            if re.search(r"\b(?:mean|average)\b", intent, re.I):
                requested_stats.append("mean")
            if re.search(r"\bmedian\b", intent, re.I):
                requested_stats.append("median")
            if any(token in text for token in ["standard deviation", " std ", "stdev"]):
                requested_stats.append("std")
            if any(token in text for token in [" skew ", "skewness"]):
                requested_stats.append("skew")
            if "kurtosis" in text:
                requested_stats.append("kurtosis")
            if requested_stats and target_columns:
                explicitly_mentioned = [
                    column
                    for column in target_columns
                    if re.search(
                        rf"(?<![A-Za-z0-9_]){re.escape(str(column))}(?![A-Za-z0-9_])",
                        intent,
                        flags=re.I,
                    )
                ]
                statistic_column = (
                    explicitly_mentioned[-1]
                    if explicitly_mentioned
                    else target_columns[-1]
                )
                params: Dict[str, Any] = {
                    "col": statistic_column,
                    "stats": requested_stats,
                }
                return "descriptive_stats", params

        if available("groupby_aggregate") and not answer_only:
            grouped_params = self._extract_groupby_params(intent, target_columns)
            if grouped_params:
                return "groupby_aggregate", grouped_params
        if available("count_rows") and count_action and not answer_only:
            if any(token in text for token in ["outlier", "row"]):
                new_col = "outliers_count" if "outlier" in text else "count"
                return "count_rows", {"new_col": new_col}

        return None, {}

    def _extract_bucketize_params(
        self,
        intent: str,
        target_columns: List[str],
    ) -> Dict[str, Any]:
        text = str(intent)
        lowered = text.lower()
        if not any(token in lowered for token in ["categori", "categoris", "categorize", "bucket", " bin "]):
            return {}

        labeled_ranges = re.findall(r"['\"]([^'\"]+)['\"]\s*\(([^)]*)\)", text)
        # Appended public clauses may repeat the same interval definition.
        labeled_ranges = list(dict(labeled_ranges).items())
        if len(labeled_ranges) < 2:
            return {}

        cut_points: List[float] = []
        for _, range_text in labeled_ranges[:-1]:
            range_match = re.search(r"(-?\d+(?:\.\d+)?)\s*[-–]\s*(-?\d+(?:\.\d+)?)", range_text)
            if not range_match:
                return {}
            cut_points.append(float(range_match.group(2)))

        new_col_match = re.search(r"(?:column|feature)\s+(?:(?:called|named)\s+)?['\"]([A-Za-z_]\w*)['\"]", text, re.I)
        source_col = target_columns[0] if target_columns else None
        if not source_col or not new_col_match:
            return {}
        return {
            "source_col": source_col,
            "new_col": new_col_match.group(1),
            "cut_points": [int(point) if point.is_integer() else point for point in cut_points],
            "labels": [label for label, _ in labeled_ranges],
        }

    def _extract_groupby_params(
        self,
        intent: str,
        target_columns: List[str],
    ) -> Dict[str, Any]:
        lowered = str(intent).lower()
        if not _grouping_requested(intent):
            return {}

        stats = [name for name in ("mean", "median", "std", "sum", "min", "max", "count")
                 if re.search(rf"\b{name}\b", lowered)
                 or (name == "std" and "standard deviation" in lowered)]
        stat = stats[0] if stats else None
        if stat is None and re.search(r"\baverage\b", lowered):
            stat = "mean"
        if stat is None:
            return {}

        compact_intent = re.sub(r"[^a-z0-9]", "", lowered)
        mentioned = [
            column
            for column in target_columns
            if re.sub(r"[^a-z0-9]", "", str(column).lower()) in compact_intent
        ]
        # 先从显式分组短语识别键，避免因列名顺序把分组列误当统计列。
        group_candidates = []
        for column in mentioned:
            # AgeGroup、age_group 可对应自然语言中的 age group；优先完整短语。
            words = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", str(column)).replace('_', ' ')
            variants = {re.escape(str(column)), re.escape(words).replace(r'\ ', r'\s+')}
            for variant in variants:
                match = re.search(
                    rf"\b(?:group(?:ed|ing)?(?:\s+(?:rows?|data|records?|entries))?\s+by|for\s+each|per)\s+(?:the\s+)?['\"]?({variant})(?![A-Za-z0-9_])",
                    intent, re.I)
                if match:
                    group_candidates.append((column, len(match.group(1))))
        if not group_candidates:
            return {}
        longest = max(length for _, length in group_candidates)
        best_groups = list(dict.fromkeys(column for column, length in group_candidates if length == longest))
        if len(best_groups) != 1:
            return {}
        group_col = best_groups[0]
        measure_candidates = [column for column in mentioned if column != group_col]
        agg_col = next(
            (
                column
                for column in measure_candidates
                if re.search(rf"\b(?:mean|average|median|standard deviation|std|sum|min|max|count)\s+(?:of\s+)?(?:the\s+)?['\"]?{re.escape(str(column))}['\"]?", lowered, re.I)
            ),
            measure_candidates[0] if len(measure_candidates) == 1 else None,
        )
        if not agg_col:
            return {}
        params = {"group_cols": [group_col], "agg_dict": {agg_col: stats if len(stats) > 1 else stat}}
        if "std" in stats and "population" in lowered:
            params["ddof"] = 0
        return params

    def _preserve_explicit_correlation_method(
        self,
        op_name: str,
        intent: str,
        params: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Ground an explicitly named correlation method into the operator call."""
        if op_name != "correlation_matrix":
            return params

        text = f" {intent.lower()} "
        grounded = dict(params)
        for method in ("pearson", "spearman", "kendall"):
            if re.search(rf"\b{method}\b", text):
                grounded["method"] = method
                break
        return grounded

    def _inherit_dependency_columns(
        self,
        explicit_columns: List[str],
        dependencies: List[int],
        execution_plan: List[Dict],
    ) -> List[str]:
        nodes_by_step = {node.get("step_id"): node for node in execution_plan}
        inherited: List[str] = list(explicit_columns)
        for dependency in dependencies:
            node = nodes_by_step.get(dependency, {})
            inherited.extend(column for column in node.get("target_columns", []) if isinstance(column, str))
            params = node.get("suggested_params", {})
            for key in ["col", "fields", "columns"]:
                value = params.get(key)
                if isinstance(value, str):
                    inherited.append(value)
                elif isinstance(value, list):
                    inherited.extend(column for column in value if isinstance(column, str))
        return list(dict.fromkeys(inherited))

    def _extract_numeric_threshold(self, text: str, default: float) -> float:
        match = re.search(r"(?:threshold(?:\s+of)?|to)\s+(\d+(?:\.\d+)?)", text)
        if match:
            return float(match.group(1))
        word_numbers = {"one": 1.0, "two": 2.0, "three": 3.0, "four": 4.0}
        for word, value in word_numbers.items():
            if re.search(rf"\b{word}\b", text):
                return value
        return default

    def _should_expand_candidate_pool(
        self,
        intent: str,
        category: str,
        strict_scores: Dict[str, int],
        best_strict_score: int,
    ) -> bool:
        query = f" {intent.lower()} "
        if category == "statistical_analysis" and not self._is_correlation_like_query(query):
            return True
        if category in {"table_query", "answer_generation", "data_transformation"}:
            return False
        if len(strict_scores) <= 1 and best_strict_score <= 1:
            return True
        if best_strict_score <= 0:
            return True
        return False

    def _expand_candidate_pool(self, intent: str, category: str, strict_candidates: Dict[str, Dict]) -> Dict[str, Dict]:
        expanded = dict(strict_candidates)
        scored_global = []
        for name, data in self.all_operators.items():
            if name == "load_table":
                continue
            card = data.get("card", {})
            if card.get("category") == "visualization":
                continue
            score = self._heuristic_score(intent, category, name)
            if score > 0 or card.get("category") == category:
                scored_global.append((name, score))

        scored_global.sort(key=lambda item: item[1], reverse=True)
        for name, _ in scored_global[:8]:
            expanded[name] = self.all_operators[name]
        return expanded

    def _extract_load_table_param(
        self,
        table_context_str: str,
        source_name: str = "",
    ) -> Dict[str, Any]:
        table_ids = [
            value.strip(" `'\"")
            for value in re.findall(
                r"Table ID[:\*]*\s*['\"]?(.*?)['\"]?(?:\n|$)",
                table_context_str,
                re.IGNORECASE,
            )
        ]
        if not table_ids:
            return {}
        table_path = table_ids[0]
        if source_name:
            normalized_source = source_name.replace("\\", "/").lower()
            source_basename = normalized_source.rsplit("/", 1)[-1]
            match = next(
                (
                    value
                    for value in table_ids
                    if value.replace("\\", "/").lower() == normalized_source
                    or value.replace("\\", "/").lower().endswith(
                        "/" + normalized_source
                    )
                    or value.replace("\\", "/").lower().rsplit("/", 1)[-1]
                    == source_basename
                ),
                None,
            )
            if match is None:
                return {}
            table_path = match
        logger.debug(f"[OperatorSelector] Fast-Path extracted table path: {table_path}")
        return {"name": table_path}

    @staticmethod
    def _binding_context(step, schema, execution_plan, snapshot=None, compact=False):
        from flowagent.core.table_summary import input_snapshot
        if snapshot is None:
            snapshot = list(input_snapshot(step, schema, execution_plan))
        available = [item for item, _, _ in snapshot]
        required = step.get("required_fields", [])
        context = {"available_artifacts": available, "required_fields": required,
                   "subtask_goal": step.get("task_goal", ""),
                   "produced_fields": step.get("produced_fields", []),
                   "expected_output": step.get("expected_output", ""),
                   "preserves_input_fields": step.get("preserves_input_fields", True),
                   "output_contract": step.get("output_contract", {})}
        # A planned field is a requirement, not evidence of the current schema.
        known_fields = {field for item in available for field in item["fields"]}
        missing = [field for field in required if field not in known_fields]
        if available and missing:
            context["field_discrepancy"] = (
                "规划所需字段未列于当前输入字段：" + json.dumps(missing, ensure_ascii=False)
                + "。observed 摘要反映实际列名，predicted 摘要可能不完整。"
                "结合原始任务、当前 Intent 和对应输入的摘要判断字段绑定；"
                "不要直接沿用过时的预测列名，也不要仅凭名称相似性替换。"
                "若返回 parameter_reason，在相应参数理由中简述字段选择依据；"
                "无法确定语义对应时说明无法绑定的原因。"
            )
        if step.get("candidate_bindings"):
            context["unverified_candidate_bindings"] = step["candidate_bindings"]
        if compact:
            # The full profile is already rendered beside this binding.
            for index, (item, summary, observed) in enumerate(snapshot):
                if summary and item["fields"] == [col["name"] for col in summary["columns"]]:
                    available[index] = dict(item, profile=summary["table_name"],
                                            source="observed" if observed else "predicted")
                    available[index].pop("fields")
            for key in ("produced_fields", "required_fields", "expected_output", "output_contract", "subtask_goal"):
                if not context[key]:
                    del context[key]
            if "field_discrepancy" in context:
                context["field_discrepancy"] = {"unlisted": missing, "predicted_may_be_incomplete": True}
        return context

    def _build_upstream_state_context(self, dependencies: List[int], execution_plan: List[Dict]) -> str:
        if not dependencies:
            return "No upstream dependencies."

        nodes_by_step = {node["step_id"]: node for node in execution_plan}
        lines = []
        for dep in dependencies:
            node = nodes_by_step.get(dep)
            if not node:
                continue
            param_text = json.dumps(node.get("suggested_params", {}), ensure_ascii=False) if node.get("suggested_params") else "{}"
            lines.append(
                f"- Step {dep}: op={node.get('operator_name')} "
                f"intent=\"{node.get('intent', '')}\" "
                f"target_columns={node.get('target_columns', [])} "
                f"suggested_params={param_text}"
            )
        return "\n".join(lines) if lines else "No upstream dependency state available."

    def _rank_candidates(self, intent: str, category: str, candidates: Dict[str, Dict]) -> List[str]:
        ranked_from_vector: List[str] = list(candidates.keys())
        try:
            cache = getattr(self, "_query_vectors", {})
            if intent not in cache:
                attempted = getattr(self, "_query_embedding_attempted", set())
                if intent in attempted:
                    raise ValueError("Query batch failed; do not repeat embedding calls")
                attempted.add(intent)
                self._query_embedding_attempted = attempted
                cache[intent] = np.asarray(self.llm_caller.embed(intent), dtype=float)
                self._query_vectors = cache
            intent_vec = cache[intent]
            candidate_vecs = {name: data["embedding"] for name, data in candidates.items() if "embedding" in data}
            vector_ranked = self._calculate_similarity(intent_vec, candidate_vecs)
            if canonical_retrieval_mode(getattr(self, "retrieval_mode", "card_similarity")) == "name_card_fusion":
                from flowagent.core.operator_retrieval.diagnostics import reciprocal_rank_fusion
                name_vecs = {name: data["name_embedding"] for name, data in candidates.items() if "name_embedding" in data}
                names = self._calculate_similarity(intent_vec, name_vecs)
                vector_ranked = reciprocal_rank_fusion(
                    {"card": [name for name, _ in vector_ranked], "name": [name for name, _ in names]},
                    self.retrieval_weights, rank_constant=self.rank_constant,
                )
            if vector_ranked:
                ranked_from_vector = [name for name, _ in vector_ranked]
                # A partial embedding index must not silently delete valid tools.
                ranked_from_vector.extend(name for name in candidates if name not in ranked_from_vector)
        except Exception as exc:
            logger.warning(f"[OperatorSelector] Vector ranking failed, using heuristic ordering: {exc}")

        if getattr(self, 'card_grounded_only', False):
            return ranked_from_vector
        return sorted(
            ranked_from_vector,
            key=lambda op_name: (
                -self._heuristic_score(intent, category, op_name),
                ranked_from_vector.index(op_name),
            ),
        )

    def _heuristic_score(self, intent: str, category: str, op_name: str) -> int:
        text = f" {intent.lower()} "
        score = 0

        if op_name == "correlation_matrix":
            score += 8 if self._is_correlation_like_query(text) else -12
        if op_name == "join_tables":
            if any(token in text for token in [" join ", " merge ", " match ", " lookup "]):
                score += 10
            if any(token in text for token in [" union ", " append ", " concatenate ", " stack "]):
                score -= 6
        if op_name == "union_tables":
            if any(token in text for token in [" union ", " append ", " concatenate ", " stack ", " combine files "]):
                score += 10
            if any(token in text for token in [" join ", " merge on "]):
                score -= 6
        if op_name == "prefix_match_join" and any(
            token in text
            for token in ["starts with", "prefix match", "longest", "most specific"]
        ):
            score += 12
        if op_name == "filter_top_fraction" and re.search(
            r"\btop\s+\d+(?:\.\d+)?\s*(?:%|percent)", text
        ):
            score += 12
        if op_name == "dense_rank_within_groups" and any(
            token in text for token in ["dense rank", "rank within", "rank per", "for each store"]
        ):
            score += 11
        if op_name == "kruskal_wallis_test" and "kruskal" in text:
            score += 14
        if op_name == "fill_missing_values" and any(
            token in text for token in ["fill missing", "impute", "replace missing"]
        ):
            score += 12
        if any(token in text for token in [" verify ", " verification ", " statement ", " supported ", " true or false "]):
            if op_name == "verify_statement":
                score += 7
        if any(token in text for token in [" difference ", " margin ", " outscored ", " scored more than ", " scored less than "]):
            if op_name == "difference_between_values":
                score += 8
            if op_name == "correlation_matrix":
                score -= 4
        if any(token in text for token in [" combined ", " total ", " sum "]):
            if op_name == "sum_numeric_values":
                score += 6
        rowwise_sum = any(
            token in text
            for token in [
                "per record",
                "for each row",
                "within each row",
                "row-wise",
                "rowwise",
                "sum of the columns",
                "summing colour columns",
            ]
        )
        if op_name == "sum_columns_rowwise" and rowwise_sum:
            score += 14
        if op_name == "sum_numeric_values" and rowwise_sum:
            score -= 12
        if any(token in text for token in [" latest ", " earliest ", " next ", " after ", " before ", " last ", " first "]):
            if op_name in {"sort_by", "select_ordered_window", "date_or_sequence_next", "top_k"}:
                score += 5
            if op_name == "correlation_matrix":
                score -= 3

        if category == "answer_generation":
            if any(token in text for token in ["how many", "count", "number of", "total", "combined", "sum"]):
                if op_name == "answer_value":
                    score += 6
                if op_name == "answer_list":
                    score -= 2
            if any(token in text for token in ["which entity", "which name", "who", "what is the only", "what is the date"]):
                if op_name in {"answer_value", "answer_list", "generate_text_answer"}:
                    score += 5
                if op_name == "year_span_difference":
                    score -= 5
            if any(token in text for token in ["how long", "difference in years", "years after", "years before"]):
                if op_name == "year_span_difference":
                    score += 6
            if " verify " in text or " statement " in text:
                if op_name == "verify_statement":
                    score += 6

        if category == "table_query":
            if any(token in text for token in ["count the number", "count rows", "how many rows"]):
                if op_name == "count_rows":
                    score += 6
            if any(token in text for token in ["filter", "where", "contains", "after", "before"]):
                if op_name == "filter_rows":
                    score += 4
            if any(token in text for token in ["greater than", "less than", "at least", "at most", "more than", "under ", "over "]):
                if op_name == "filter_rows":
                    score += 7
                if op_name == "top_k":
                    score -= 4
            if any(token in text for token in ["sort", "descending", "ascending"]):
                if op_name == "sort_by":
                    score += 5
            if any(token in text for token in ["top", "first row", "highest", "lowest"]):
                if op_name == "top_k":
                    score += 4
            if any(token in text for token in ["immediately after", "next record", "following"]):
                if op_name == "date_or_sequence_next":
                    score += 8
                if op_name == "row_lookup":
                    score += 2
            if any(token in text for token in ["lookup", "find the row", "only matching row", "first occurrence"]):
                if op_name == "row_lookup":
                    score += 5
            if any(token in text for token in ["three consecutive years", "consecutive years", "same record"]):
                if op_name == "find_consecutive_repeats":
                    score += 8
                if op_name == "year_span_difference":
                    score -= 4
            if any(token in text for token in ["sum", "combined", "total amount", "combined value"]):
                if op_name == "sum_numeric_values":
                    score += 7
            if any(token in text for token in ["group by", "count occurrences", "most frequent"]):
                if op_name == "groupby_aggregate":
                    score += 7
            if any(token in text for token in ["check if", "verify if", "all rows", "matches the statement"]):
                if op_name == "filter_rows":
                    score += 2

        if category == "data_transformation":
            if any(token in text for token in [" categorize", " categorise", " bucket", " bin ", " range group"]):
                if op_name == "bucketize_numeric_column":
                    score += 9
                if op_name == "derive_numeric_column":
                    score -= 4
            if any(token in text for token in ["extract", "country from", "month from", "points scored from"]):
                if op_name == "extract_pattern":
                    score += 7
            if op_name == "construct_date_column" and (
                "first day" in text
                or ("year" in text and "month" in text and "date" in text)
            ):
                score += 12
            if op_name == "split_text_column" and any(
                token in text for token in ["split", "before the delimiter", "after the delimiter"]
            ):
                score += 12
            if op_name == "build_text_key" and any(
                token in text
                for token in ["first initial", "matching key", "concatenate", "compose key"]
            ):
                score += 11
            if op_name == "sum_columns_rowwise" and rowwise_sum:
                score += 4

        card_category = self.all_operators.get(op_name, {}).get("card", {}).get("category")
        if card_category == category:
            score += 1

        return score

    def _select_best_op_with_llm(
        self,
        step_id: int,
        intent: str,
        category: str,
        candidate_names: List[str],
        table_context_str: str,
        upstream_state_str: str,
        *, statistical_assessment: bool = False, statistical_task: Optional[str] = None,
        predict_schema: bool = False,
    ) -> tuple[Optional[str], Dict[str, Any]]:
        candidate_ops_dict = {
            name: self.all_operators[name]
            for name in candidate_names
            if name in self.all_operators
        }
        options_str = format_operator_signatures(candidate_ops_dict)
        card_only = getattr(self, "card_grounded_only", False)
        prompt = OPERATOR_SELECTION_TEMPLATE.format(
            step_id=step_id,
            intent=intent,
            category=category,
            table_context_str=table_context_str,
            upstream_state_str=upstream_state_str,
            candidate_names=", ".join(candidate_names),
            options=options_str,
            binding_fields=_BINDING_FIELDS if card_only else "",
            binding_rules=SINGLE_ARTIFACT_BINDING_RULES if card_only else "",
        )

        if predict_schema:
            from flowagent.core.table_summary import schema_prediction_context
            prompt += schema_prediction_context(candidate_ops_dict)
        if statistical_assessment:
            prompt += ("\nFor this step, include statistical_applicability in the same JSON response. "
                       "For a non-statistical step it must be null. For a statistical step return "
                       '{"status":"applicable|not_applicable|unknown","columns":["exact column name"],'
                       '"applicable_methods":["exact StatQA method name"],"reason":"concise evidence"}. '
                       "List all methods in the current task knowledge that fit the question and supplied "
                       "statistical evidence, not just the recommended executable operator or its methods. "
                       "Include a specified control or strata column last. Use exact column and method names. "
                       "Use only provided evidence; missing or uncertain conditions remain unknown. "
                       "Status describes the recommended executable method, or unknown if no operator matches. "
                       "Keep the single operator_name and suggested_params interface unchanged. "
                       "If no executable operator matches, return operator_name null and still include the statistical assessment. "
                       "Keep explicitly requested methods for execution, including Pearson, even if normality is rejected. "
                       f"Statistical task: {statistical_task or 'none'}.\n")
        local = getattr(self, "_local_grammars", {}).get(step_id)
        if local is not None:
            prompt += "\n局部文法 Ghat（算子与参数约束）：\n" + local["grammar"]
        try:
            response = self.llm_caller.call(prompt)
            logger.debug(f"[OperatorSelector] LLM Raw Response for Step {step_id}:\n{response}")
            parsed = self._parse_selection_response(response)
        except Exception as exc:
            logger.error(f"[OperatorSelector] LLM interaction failed at Step {step_id}: {exc}")
            return None, {}

        if parsed is None and getattr(self, "allow_json_repair", True):
            repaired = self._request_json_repair(step_id, candidate_names, response)
            parsed = self._parse_selection_response(repaired) if repaired else None

        if parsed is None:
            return None, {}

        name, params = self._validate_selection(parsed, step_id, intent, category, candidate_names)
        # Statistical method evidence is independent of executable operator coverage.
        if statistical_assessment:
            self._selection_reasons.setdefault(str(step_id), {})["statistical_applicability"] = parsed.get("statistical_applicability")
        if name and local is not None:
            from flowagent.core.dsl.grammar_specialization import validate_binding
            from lark.exceptions import LarkError
            try:
                validate_binding(local, name, params, parsed.get("input_bindings", {}))
            except (ValueError, TypeError, LarkError) as exc:
                logger.warning(f"Local grammar rejected step {step_id}: {exc}")
                self._selection_reasons.setdefault(str(step_id), {})["no_match_reason"] = str(exc)
                return None, {}
        return name, params

    def _validate_selection(self, parsed, step_id, intent, category, candidate_names):
        op_name = parsed.get("operator_name")
        params = parsed.get("suggested_params", {}) or {}
        if not isinstance(params, dict):
            return None, {}
        if op_name is None:
            reasons = getattr(self, "_selection_reasons", None)
            if reasons is not None:
                reasons[str(step_id)] = {"no_match_reason": str(parsed.get("no_match_reason") or "")}
            logger.info(
                f"[OperatorSelector] Step {step_id} returned explicit NO_MATCH: "
                f"{parsed.get('no_match_reason', '')}"
            )
            return None, {}
        if op_name not in candidate_names:
            logger.warning(f"[OperatorSelector] Step {step_id} returned operator outside candidate set: {op_name}")
            return None, {}

        if (
            op_name in {"answer_value", "answer_list", "generate_text_answer"}
            and category != "answer_generation"
            and not re.search(
                r"\b(?:generate|format|compose|return)\b.*\b(?:answer|response|output)\b",
                intent,
                flags=re.I,
            )
        ):
            logger.warning(
                f"[OperatorSelector] Step {step_id} rejected terminal answer operator "
                f"'{op_name}' for analytical category '{category}'."
            )
            return None, {}

        if self._heuristic_score(intent, category, op_name) < -1:
            logger.warning(f"[OperatorSelector] Step {step_id} selected semantically weak operator: {op_name}")
            return None, {}

        card_only = getattr(self, "card_grounded_only", False)
        if card_only and any(not isinstance(parsed.get(key, {}), dict)
                             for key in ("input_bindings", "result_ports")):
            return None, {}
        cleaned = dict(params) if card_only else self._clean_params(op_name, params)
        raw_parameter_reason = parsed.get("parameter_reason", {})
        parameter_reason = (
            {str(key): str(value).strip() for key, value in raw_parameter_reason.items()
             if str(value).strip()}
            if isinstance(raw_parameter_reason, dict) else {}
        )
        reasons = getattr(self, "_selection_reasons", None)
        if reasons is not None:
            reasons[str(step_id)] = {"reason": str(parsed.get("selection_reason") or "").strip(),
                                     "parameter_reason": parameter_reason,
                                     "statistical_applicability": parsed.get("statistical_applicability"),
                                     "parameters": dict(cleaned),
                                     "input_bindings": parsed.get("input_bindings", {}),
                                     "result_ports": parsed.get("result_ports", {}),
                                     **({"predicted_output_schema": parsed.get("predicted_output_schema")}
                                        if "predicted_output_schema" in parsed else {})}
        return op_name, cleaned

    def _parse_selection_response(self, response: str) -> Optional[Dict[str, Any]]:
        clean_resp = response.strip()
        if "```json" in clean_resp:
            clean_resp = clean_resp.split("```json", 1)[1].split("```", 1)[0].strip()
        elif "```" in clean_resp:
            clean_resp = clean_resp.split("```", 1)[1].split("```", 1)[0].strip()

        try:
            data = json.loads(clean_resp)
            return data if isinstance(data, dict) else None
        except Exception:
            pass

        # Preserve Python literal booleans/None without executing generated code.
        try:
            data = ast.literal_eval(clean_resp)
            if isinstance(data, dict):
                return data
        except (ValueError, SyntaxError, MemoryError, RecursionError):
            pass

        match = re.search(r"\{[\s\S]*\}", clean_resp)
        if match:
            try:
                data = json.loads(match.group(0))
                return data if isinstance(data, dict) else None
            except Exception:
                return None
        return None

    def _request_json_repair(self, step_id: int, candidate_names: List[str], raw_response: str) -> Optional[str]:
        repair_prompt = (
            "Repair the following operator-selection response into strict JSON.\n"
            f"Allowed operator_name values: {candidate_names}, or null for NO_MATCH.\n"
            "Return exactly one JSON object with keys operator_name, suggested_params, "
            "input_bindings, result_ports, selection_reason, parameter_reason, and no_match_reason. "
            "Preserve the supplied bindings, any parameter-level reasons, predicted_output_schema and statistical_applicability if present.\n"
            "Do not add explanations.\n"
            f"Broken response:\n{raw_response}"
        )
        try:
            repaired = self.llm_caller.call(repair_prompt)
            logger.debug(f"[OperatorSelector] JSON repair response for Step {step_id}:\n{repaired}")
            return repaired
        except Exception as exc:
            logger.warning(f"[OperatorSelector] JSON repair failed at Step {step_id}: {exc}")
            return None

    def _clean_params(self, op_name: str, params: Dict[str, Any]) -> Dict[str, Any]:
        if op_name not in self.all_operators:
            return {}

        valid_args = []
        op_card = self.all_operators[op_name]["card"]
        card_args = list(op_card.get("input_ports", [])) + list(
            op_card.get("parameter_schema", op_card.get("parameters", op_card.get("args", [])))
        )

        if isinstance(card_args, list):
            for arg in card_args:
                if isinstance(arg, dict) and "name" in arg:
                    valid_args.append(arg["name"])
                elif isinstance(arg, str):
                    valid_args.append(arg)
        elif isinstance(card_args, dict):
            valid_args = list(card_args.keys())

        if not valid_args:
            return {}

        cleaned_params = {key: value for key, value in params.items() if key in valid_args}
        hallucinated = set(params) - set(cleaned_params)
        if hallucinated:
            logger.warning(f"[OperatorSelector] Removed hallucinated params for <g>{op_name}</g>: {hallucinated}")
        return cleaned_params

    def _calculate_similarity(self, query_vec: np.ndarray, candidates: Dict[str, np.ndarray]) -> List[tuple]:
        try:
            query = np.asarray(query_vec, dtype=float)
            if query.ndim != 1 or not np.isfinite(query).all() or not np.linalg.norm(query):
                return []
            scored = []
            for name, vector in candidates.items():
                try:
                    values = np.asarray(vector, dtype=float)
                    if values.shape != query.shape or not np.isfinite(values).all():
                        continue
                    norm = np.linalg.norm(values)
                    if norm:
                        scored.append((name, float(np.dot(values, query) / (norm * np.linalg.norm(query)))))
                except (TypeError, ValueError):
                    continue
            return sorted(scored, key=lambda item: (-item[1], item[0]))
        except (TypeError, ValueError):
            return []

    def _extract_columns_from_text(self, text: str, table_schema: Dict) -> List[str]:
        if not text:
            return []
        try:
            available_cols = []
            if "columns" in table_schema:
                available_cols = table_schema["columns"]
            else:
                for _, value in table_schema.items():
                    if isinstance(value, dict) and "columns" in value:
                        available_cols = value["columns"]
                        break

            found = []
            for col in available_cols:
                if re.search(r"\b" + re.escape(str(col)) + r"\b", text, re.IGNORECASE):
                    found.append(col)
            return found
        except Exception as exc:
            logger.debug(f"[OperatorSelector] Column extraction failed: {exc}")
            return []

    def _is_correlation_like_query(self, text: str) -> bool:
        return any(token in text for token in [" correlation ", " correlate ", " relationship ", " associated with "])
