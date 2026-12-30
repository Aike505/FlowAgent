"""
将已选择并绑定参数的算子步骤编译为 FlowDSL。
关键要素：局部流程、具名参数、结果引用及 main 中的子流程调用。
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Mapping

from flowagent.library.library_loader_local import _build_card
from flowagent.schemas.planning import GlobalPlan, PlanningSchemaError


class GenerationError(ValueError):
    """The selection cannot be faithfully translated into FlowDSL."""


def _identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z_]\w*', value):
        raise GenerationError(f'Invalid DSL identifier: {value!r}')
    return value


def _literal(value):
    if isinstance(value, bool):
        return 'true' if value else 'false'
    if value is None:
        return 'null'
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, (int, float)) and math.isfinite(value):
        return str(value)
    if isinstance(value, list):
        return '[' + ', '.join(_literal(item) for item in value) + ']'
    if isinstance(value, dict) and all(isinstance(key, str) for key in value):
        return '{' + ', '.join(f'{_literal(key)}: {_literal(item)}' for key, item in value.items()) + '}'
    raise GenerationError(f'Unsupported DSL literal: {value!r}')


def _cards(index_path, selections):
    index_path = Path(index_path)
    index = json.loads(index_path.read_text(encoding='utf-8'))
    cards = {item['name']: json.loads((index_path.parent / item['card']).read_text(encoding='utf-8'))
             for item in index['operators']}
    for selection in selections:
        for step in selection['steps']:
            adaptation = step.get('adaptation')
            if adaptation:
                card_path, code_path = Path(adaptation['card']), Path(adaptation['code'])
                if not card_path.is_file() or not code_path.is_file():
                    raise GenerationError(f"Step {step['step_id']}: missing temporary operator files")
                card = json.loads(card_path.read_text(encoding='utf-8'))
                if card.get('name') != step.get('operator'):
                    raise GenerationError(f"Step {step['step_id']}: temporary operator name mismatch")
                cards[card['name']] = card
    normalized = {}
    for name, card in cards.items():
        ports = card.get('input_ports', [])
        metadata = {**card, 'physical_category': card['category'], 'physical_operator': name,
                    'input_type': 'dataframe' if len(ports) == 1 and ports[0]['name'] == 'df' else 'multi_dataframe'}
        normalized_card = {**card, **_build_card(name, metadata)}
        for parameter in normalized_card['parameter_schema']:
            if not parameter.get('optional', False):
                parameter.pop('default', None)
        normalized[name] = {'card': normalized_card}
    return normalized


def _flow(subtask, selection, cards):
    """Render the selected plan; DSL validation is a separate stage."""
    if selection.get('status') != 'pass':
        raise GenerationError(f"Subtask {subtask['id']}: operator selection is not complete")
    aliases = {value: key for key, value in subtask['inputs'].items()}
    lines = [f"  flow {subtask['flow']}({', '.join(subtask['inputs'])}) {{"]
    for step in selection['steps']:
        args = {key: ('[' + ', '.join(aliases.get(item, item) for item in ref) + ']'
                      if isinstance(ref, list) else aliases.get(ref, ref))
                for key, ref in step.get('inputs', {}).items()}
        args.update({key: _literal(value) for key, value in step.get('parameters', {}).items()})
        lines.append(f"    step_{step['step_id']} = op {step['operator']}({', '.join(f'{k}={v}' for k, v in args.items())})")
    lines.append('    return {' + ', '.join(f'{name}: {ref}' for name, ref in selection['output_bindings'].items()) + '}')
    lines.append('  }')
    return lines


def generate_dsl(selection_data, global_data, index_path, output_dir):
    """Write one complete DSL and a compact result; never call an LLM."""
    case_id = selection_data['case_id']
    stem = re.sub(r'[^A-Za-z0-9_-]+', '_', case_id).strip('_')
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {'case_id': case_id, 'subtask_ids': [item['subtask_id'] for item in selection_data['subtasks']],
              'status': 'failed', 'dsl_file': None, 'message': ''}
    try:
        global_plan = global_data.get('global_plan', global_data)
        selections = {item['subtask_id']: item['selection'] for item in selection_data['subtasks']}
        if set(selections) != {item['id'] for item in global_plan['subtasks']}:
            raise GenerationError('Selection subtasks do not match the global plan')
        plan = GlobalPlan.from_dict(global_plan)
        main = MainCompiler().compile(plan)
        lines = ['analysis task {']
        for task in global_plan['subtasks']:
            lines.extend(_flow(task, selections[task['id']], None))
        lines.append('  main {')
        for run in main['statements']:
            args = ', '.join(f'{_identifier(key)}={value}' for key, value in run['args'].items())
            lines.append(f"    {_identifier(run['result_var'])} = run {_identifier(run['flow_name'])}({args})")
        lines.append('    return {' + ', '.join(f'{_identifier(k)}: {v}' for k, v in main['returns'].items()) + '}')
        lines.extend(['  }', '}'])
        code = '\n'.join(lines) + '\n'
        target = output_dir / f'{stem}.flowdsl'
        target.write_text(code, encoding='utf-8')
        report.update(status='pass', dsl_file=target.name, message='DSL 已生成，尚未校验。')
    except (GenerationError, ValueError, KeyError, TypeError, OSError) as exc:
        report['message'] = f'{type(exc).__name__}: {exc}'
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--selection', type=Path, required=True)
    parser.add_argument('--global-plan', type=Path, required=True)
    parser.add_argument('--library-index', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, default=Path(__file__).parent / 'data')
    args = parser.parse_args()
    selection = json.loads(args.selection.read_text(encoding='utf-8'))
    plan = json.loads(args.global_plan.read_text(encoding='utf-8'))
    result = generate_dsl(selection, plan, args.library_index, args.output_dir)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result['status'] == 'pass' else 1

class MainCompiler:
    """Deterministically compile a GlobalPlan into Flow-level run statements."""

    def compile(self, plan: GlobalPlan) -> dict[str, Any]:
        # 全局依赖决定稳定拓扑顺序；main 由编译器构造，不再次请求模型拼接代码。
        ordered_subtasks = self._stable_topological_order(plan)
        run_by_subtask = {
            subtask.id: self._run_variable(subtask.id, index)
            for index, subtask in enumerate(ordered_subtasks, 1)
        }

        statements: list[dict[str, Any]] = []
        for subtask in ordered_subtasks:
            args = {
                parameter: self._compile_reference(reference, run_by_subtask)
                for parameter, reference in subtask.inputs.items()
            }
            statements.append(
                {
                    "type": "run",
                    "subtask_id": subtask.id,
                    "result_var": run_by_subtask[subtask.id],
                    "flow_name": subtask.flow,
                    "args": args,
                }
            )

        payload = {
            "statements": statements,
            # 只暴露全局规划选择的最终 Flow 返回口，其他结果仍在共享池中。
            "returns": {
                f"{subtask.id}_{output}": f"{run_by_subtask[subtask.id]}.{output}"
                for subtask in ordered_subtasks if subtask.id in plan.output_subtasks
                for output in subtask.outputs
                if not plan.output_tables or f"{subtask.id}.{output}" in plan.output_tables
            },
            "subtask_to_flow": {
                subtask.id: subtask.flow for subtask in ordered_subtasks
            },
            "subtask_to_run": run_by_subtask,
        }
        canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        payload["main_hash"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        return payload

    @staticmethod
    def to_code(main_ast: dict[str, Any]) -> str:
        lines = ["main {"]
        for statement in main_ast.get("statements", []):
            args = ", ".join(
                f"{name}={value}" for name, value in statement.get("args", {}).items()
            )
            lines.append(
                f"  {statement['result_var']} = run {statement['flow_name']}({args})"
            )
        if main_ast.get("returns"):
            lines.append("  return {")
            items = list(main_ast["returns"].items())
            for index, (name, reference) in enumerate(items):
                lines.append(f"    {name}: {reference}" + ("," if index < len(items) - 1 else ""))
            lines.append("  }")
        lines.append("}")
        return "\n".join(lines)

    def _stable_topological_order(self, plan: GlobalPlan):
        by_id = {subtask.id: subtask for subtask in plan.subtasks}
        original_index = {subtask.id: index for index, subtask in enumerate(plan.subtasks)}
        indegree = {subtask.id: 0 for subtask in plan.subtasks}
        children: dict[str, set[str]] = defaultdict(set)

        for subtask in plan.subtasks:
            for reference in subtask.inputs.values():
                if reference.startswith("contract."):
                    continue
                source_id = reference.split(".", 1)[0]
                if source_id == subtask.id:
                    raise PlanningSchemaError(f"Subtask {subtask.id} cannot depend on itself")
                if subtask.id not in children[source_id]:
                    children[source_id].add(subtask.id)
                    indegree[subtask.id] += 1

        ready = sorted(
            (subtask_id for subtask_id, degree in indegree.items() if degree == 0),
            key=original_index.__getitem__,
        )
        ordered = []
        while ready:
            current = ready.pop(0)
            ordered.append(by_id[current])
            for child in sorted(children[current], key=original_index.__getitem__):
                indegree[child] -= 1
                if indegree[child] == 0:
                    ready.append(child)
                    ready.sort(key=original_index.__getitem__)

        if len(ordered) != len(plan.subtasks):
            raise PlanningSchemaError("GlobalPlan contains a cyclic subtask dependency")
        return ordered

    @staticmethod
    def _run_variable(subtask_id: str, fallback_index: int) -> str:
        match = re.fullmatch(r"[sS](\d+)", subtask_id)
        return f"r{match.group(1)}" if match else f"r{fallback_index}"

    @staticmethod
    def _compile_reference(reference: str, run_by_subtask: dict[str, str]) -> str:
        if reference.startswith("contract."):
            return reference
        source_id, field_name = reference.split(".", 1)
        if source_id not in run_by_subtask:
            raise PlanningSchemaError(f"Reference uses unknown subtask: {reference}")
        return f"{run_by_subtask[source_id]}.{field_name}"



class HierarchicalFlowCompiler:
    """Assemble validated local Flow bodies and a deterministic main program."""

    def __init__(self, main_compiler: MainCompiler | None = None) -> None:
        self.main_compiler = main_compiler or MainCompiler()

    def compile(
        self,
        plan: GlobalPlan,
        local_flows: Mapping[str, Mapping[str, Any]],
        analysis_name: str = "table_analysis",
    ) -> dict[str, Any]:
        plan_ids = {subtask.id for subtask in plan.subtasks}
        # 全局子任务与局部 Flow 必须一一对应，防止组装时遗漏或增加未规划分支。
        if set(local_flows) != plan_ids:
            raise PlanningSchemaError(
                "Local Flow set must match GlobalPlan subtasks exactly; "
                f"expected={sorted(plan_ids)}, actual={sorted(local_flows)}"
            )

        flows: dict[str, dict[str, Any]] = {}
        for subtask in plan.subtasks:
            local = deepcopy(dict(local_flows[subtask.id]))
            params = list(local.get("params", subtask.inputs.keys()))
            if set(params) != set(subtask.inputs):
                raise PlanningSchemaError(
                    f"Flow {subtask.flow} params must match subtask {subtask.id} inputs"
                )
            returns = dict(local.get("returns", {}))
            # 命名返回口是跨子任务的数据接口，顺序与全局声明共同构成编译约束。
            if tuple(returns) != tuple(subtask.outputs):
                raise PlanningSchemaError(
                    f"Flow {subtask.flow} returns must match declared outputs "
                    f"{subtask.outputs}, got {tuple(returns)}"
                )
            flows[subtask.flow] = {
                "params": params,
                "ops": list(local.get("ops", [])),
                "returns": returns,
                "completion_condition": subtask.completion_condition.to_dict(),
                "subtask_id": subtask.id,
            }

        return {
            "type": "analysis",
            "name": analysis_name,
            "flows": flows,
            "main": self.main_compiler.compile(plan),
        }

if __name__ == '__main__':
    raise SystemExit(main())
