"""Plan each global subtask using incrementally selected operator cards."""
import json
from pathlib import Path

from flowagent.core.operator_retrieval.incremental_selection import select_incrementally
from flowagent.core.operator_retrieval.operator_selector import OperatorSelector
from flowagent.core.task_planning.category_planner import CategoryPlanner, CapabilityPlanningError, GlobalReplanRequired
from flowagent.core.table_summary import format_summary, planning_schema


class LocalTaskPlanner:
    def __init__(self, llm_caller, operators, *, retrieval_mode="card_similarity",
                 retrieval_weights=None, retrieval_rank_constant=60, state_mode="predicted"):
        if state_mode not in {"predicted", "observed"}:
            raise ValueError("state_mode must be predicted or observed")
        self.state_mode = state_mode
        self.all_operators = dict(operators)
        self.operator_selector = OperatorSelector(
            self.all_operators, llm_caller, retrieval_mode=retrieval_mode,
            retrieval_weights=retrieval_weights, rank_constant=retrieval_rank_constant)
        self.category_planner = CategoryPlanner(llm_caller)
        self.last_planning_trace = {}
        self.last_local_failure = {}

    @staticmethod
    def _subtask_table_context(subtask, global_plan, table_schema, contract_paths, upstream_summaries=None, observed=False):
        by_id = {item.id: item for item in global_plan.subtasks}
        schema = {}
        for parameter, reference in subtask.inputs.items():
            if reference.startswith("contract."):
                name = reference.split(".", 1)[1]
                path = contract_paths[name]
                schema[path] = {**table_schema[path], "source_artifact": reference}
            else:
                source_id, output = reference.split(".", 1)
                spec = by_id[source_id].output_artifacts[output]
                schema[parameter] = {"columns": list(spec.available_fields),
                    "logical_name": parameter, "source_artifact": reference,
                    "artifact_type": spec.kind,
                    "row_count": None}
                if reference in (upstream_summaries or {}):
                    schema[parameter] = {**planning_schema(upstream_summaries[reference], reference,
                                         observed=observed, artifact_type=spec.kind), "logical_name": parameter}
        return schema, format_summary(schema)

    @staticmethod
    def _enrich_local_goal(subtask, question, descriptions):
        # Older callers supply an already scoped sequence rather than an ID map.
        if isinstance(descriptions, (list, tuple)):
            covered = list(descriptions)
        else:
            covered = [descriptions[item] for item in subtask.covers if item in descriptions]
        return "Current subtask goal: " + subtask.goal + ("\nBackground requirements (context only; do not repeat upstream work):\n- " + "\n- ".join(covered) if covered else "")

    def select_capabilities(self, capabilities, schema, summary, goal, *, library_dir, task_id, output_contract, max_replans=2,
                            runtime_artifacts=None, published_artifacts=None):
        selection_schema = {value.get("logical_name", key): value for key, value in schema.items()}
        return select_incrementally(
            self.operator_selector, capabilities, selection_schema, summary, goal,
            library_dir=Path(library_dir), task_id=task_id, output_contract=output_contract,
            max_replans=max_replans, runtime_artifacts=runtime_artifacts,
            published_artifacts=published_artifacts)

    def plan(self, prepared, library_dir, task_id):
        self.last_local_failure = {}
        if prepared is None or prepared.get('status') == 'needs_clarification':
            self.last_local_failure = {'status': 'needs_clarification',
                                       'clarification': (prepared or {}).get('clarification', {})}
            return {'status': 'needs_clarification', 'subtasks': [], **self.last_local_failure}
        global_plan, contract = prepared["global_plan"], prepared["contract"]
        descriptions = {item.id: " ".join((item.description, *item.constraints))
                        for item in contract.requirements}
        categories = sorted({item["card"]["category"] for item in self.all_operators.values()})
        subtasks = []
        summaries, artifacts = {}, {}
        observed = self.state_mode == "observed"
        if observed:
            from flowagent.core.execution.table_loader import load_tables
            artifacts = {f"contract.{name}": value for name, value in load_tables(prepared["contract_paths"]).items()}
        for subtask in global_plan.subtasks:
            schema, summary = self._subtask_table_context(
                subtask, global_plan, prepared["table_schema"], prepared["contract_paths"], summaries, observed)
            for parameter, requirement in subtask.input_artifacts.items():
                ref = subtask.inputs.get(parameter, '')
                if ref.startswith('contract.'):
                    name = ref.split('.', 1)[1]
                    source = schema.get(prepared['contract_paths'][name], {})
                else:
                    source = schema.get(parameter, {})
                available = set(source.get('columns') or ())
                missing = set(requirement.required_fields) - available if available else set()
                if missing:
                    failure = {'status': 'needs_global_planning',
                               'reason': f'输入 {parameter} 的声明产物缺少字段 {sorted(missing)}'}
                    self.last_local_failure = failure
                    subtasks.append({'subtask_id': subtask.id, 'capability_planning': failure})
                    return {'status': failure['status'], 'analysis_contract': contract.to_dict(),
                            'global_plan': global_plan.to_dict(), 'subtasks': subtasks}
            goal = self._enrich_local_goal(subtask, prepared["planning_context"].question, descriptions)
            output_contract = {name: spec.to_dict() for name, spec in subtask.output_artifacts.items()}
            input_contract = {key: {'source': value.get('source_artifact', f'contract.{value.get("logical_name", key)}'),
                                    'type': value.get('artifact_type', 'table'), 'fields': value.get('columns', [])}
                              for key, value in schema.items()}
            summary += "\nDECLARED SUBTASK INPUTS: " + json.dumps(input_contract, ensure_ascii=False)
            try:
                capabilities = self.category_planner.plan_capabilities(
                    goal, schema, summary, categories, output_contract=output_contract)
            except CapabilityPlanningError as exc:
                failure = {'status': 'needs_global_planning' if isinstance(exc, GlobalReplanRequired) else 'unverified',
                           'reason': str(exc), 'attempt': self.category_planner.last_attempt}
                self.last_local_failure = failure
                subtasks.append({'subtask_id': subtask.id, 'capability_planning': failure})
                return {'status': failure['status'], 'analysis_contract': contract.to_dict(),
                        'global_plan': global_plan.to_dict(), 'subtasks': subtasks}
            published = {}
            selection = self.select_capabilities(
                capabilities, schema, summary, goal, library_dir=library_dir,
                task_id=f"{task_id}_{subtask.id}", output_contract=output_contract,
                runtime_artifacts=({ref: artifacts[ref] for ref in subtask.inputs.values()} if observed else None),
                published_artifacts=published)
            for name, value in published.items():
                artifacts[f"{subtask.id}.{name}"] = value
            for name, summary_value in selection.get("output_summaries", {}).items():
                summaries[f"{subtask.id}.{name}"] = {**summary_value, "table_name": f"{subtask.id}.{name}"}
            subtasks.append({"subtask_id": subtask.id, "capabilities": capabilities,
                             "capability_outputs": self.category_planner.last_attempt['outputs'],
                             "capability_attempt": self.category_planner.last_attempt, "selection": selection})
            if selection["status"] != "pass":
                self.last_local_failure = selection
                break
        return {"status": "pass" if len(subtasks) == len(global_plan.subtasks)
                and all(item["selection"]["status"] == "pass" for item in subtasks) else "unverified",
                "analysis_contract": contract.to_dict(), "global_plan": global_plan.to_dict(),
                "subtasks": subtasks}

    def get_runtime_operators(self):
        return dict(self.all_operators)
