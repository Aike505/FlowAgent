"""Observe upstream Flow artifacts using registered local execution only."""
import json
import re
import pandas as pd
from flowagent.core.table_summary import get_table_summary, planning_schema


def observed_schema(frame: pd.DataFrame, reference: str) -> dict:
    return planning_schema(get_table_summary(frame, reference), reference)


def direct_output_iqr(flow: dict, output_name: str) -> dict | None:
    """只追踪透传列投影后的直接 IQR 输出，不跨未知变换推断血缘。"""
    reference = flow.get('returns', {}).get(output_name, '')
    nodes = {str(node.get('result_var')): node for node in flow.get('ops', [])}
    visited = set()
    while isinstance(reference, str) and '.' in reference:
        variable, port = reference.split('.', 1)
        if port != 'out_1' or variable in visited or variable not in nodes:
            return None
        visited.add(variable)
        node = nodes[variable]
        args = node.get('args', {})
        if node.get('name') == 'filter_outliers_iqr':
            if args.get('group_cols') or args.get('drop_missing', True) is not True:
                return None
            return {'col': args.get('col'), 'multiplier': args.get('multiplier', 1.5)}
        if node.get('name') != 'select_columns':
            return None
        reference = args.get('df')
    return None


def remove_repeated_iqr_step(steps: list[dict], goal: str, upstream: dict | None) -> tuple[list[dict], bool]:
    """仅当实际输入已完成相同过滤且目标是后续计算时，省略重复过滤。"""
    if not upstream or not re.match(r'^\s*(?:calculate|compute|estimate|summari[sz]e)\b', goal, re.I):
        return steps, False
    if re.search(r'\b(?:repeat|repeatedly|iterative|iteratively|again|further|additional)\b|迭代|重复过滤|再次', goal, re.I):
        return steps, False
    column = str(upstream.get('col') or '')
    if not column or float(upstream.get('multiplier', 1.5)) != 1.5:
        return steps, False
    result = [dict(step) for step in steps]
    for step in result:
        intent = str(step.get('intent', ''))
        # 复合步骤“计算统计量，计算前过滤 IQR”不能整步删除：只去掉已完成的过滤子句。
        combined = re.match(r'^(.*?\b(?:mean|median|standard deviation|variance|std(?:dev)?)\b.*?)(?:\s+after\s+(?:filtering|removing|excluding)\b.*\b(?:iqr|interquartile)\b.*)$', intent, re.I)
        if combined and re.search(rf'(?<![A-Za-z0-9_]){re.escape(column)}(?![A-Za-z0-9_])', combined.group(1), re.I):
            step['intent'] = combined.group(1).strip()
            return result, True
        if not (re.search(r'\b(?:remove|filter|exclude)\b', intent, re.I)
                and re.search(r'\b(?:iqr|interquartile)\b', intent, re.I)
                and re.search(rf'(?<![A-Za-z0-9_]){re.escape(column)}(?![A-Za-z0-9_])', intent, re.I)):
            continue
        if re.search(r'\b(?:multiplier|factor|threshold)\s*(?:=|of|:)?\s*(?!1\.5\b)\d', intent, re.I):
            continue
        sid = step['step_id']
        if not any(sid in other.get('dependencies', []) for other in result if other is not step):
            continue
        for other in result:
            if other is not step and sid in other.get('dependencies', []):
                other['dependencies'] = list(dict.fromkeys(
                    dep for old in other['dependencies']
                    for dep in (step.get('dependencies', []) if old == sid else [old])))
        return [other for other in result if other is not step], True
    return steps, False


def materialize_local_outputs(operators: dict, flow: dict, inputs: dict) -> dict:
    from flowagent.core.execution.executor import DSLExecutor
    from flowagent.core.execution.validator import DSLValidator
    ast = {"type": "analysis", "name": "observe_upstream",
           "flows": {"observe": flow},
           "main": {"statements": [{"result_var": "r1", "flow_name": "observe",
                     "args": {name: f"contract.{name}" for name in inputs}}], "returns": {}}}
    code = DSLValidator(operators).ast_to_code(ast)
    result = DSLExecutor(operators, healing_mode="off", bounded_recovery=False).run(
        code, tables={name: frame.copy(deep=True) for name, frame in inputs.items()})
    if not isinstance(result, dict):
        raise TypeError("Upstream Flow must publish named artifacts")
    return result
