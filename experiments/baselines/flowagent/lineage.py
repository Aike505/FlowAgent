"""检查沿同一数据路径重复执行、且会改变阈值的 IQR 过滤。"""
from __future__ import annotations

import json
import re


def repeated_iqr_filters(analysis: dict, instruction: str = '') -> list[dict]:
    """输入编译后的层次 AST；输出可确认重复的节点，不推断未知算子行为。"""
    if re.search(r'\b(iterative|iteratively|repeat|repeatedly)\b|迭代|重复.*过滤', instruction, re.I):
        return []
    flow_outputs = {}
    issues = []
    for call in analysis.get('main', {}).get('statements', []):
        flow = analysis.get('flows', {}).get(call.get('flow_name'), {})
        states = {param: flow_outputs.get(ref, frozenset()) for param, ref in call.get('args', {}).items()}
        for op in flow.get('ops', []):
            args = op.get('args', {})
            inherited = states.get(args.get('df'), frozenset())
            if op.get('name') == 'filter_outliers_iqr':
                # 参数相同才认为重复；group_cols 不同则属于不同统计操作。
                key = json.dumps({'col': args.get('col'), 'multiplier': args.get('multiplier', 1.5),
                                  'group_cols': args.get('group_cols')}, sort_keys=True, ensure_ascii=False)
                if key in inherited:
                    issues.append({'flow': call['flow_name'], 'operator': op['name'], 'column': args.get('col')})
                state = inherited | {key}
            elif op.get('name') == 'select_columns':
                state = inherited
            else:
                # 未知变换可能改变分布，不能断言仍是同一次过滤。
                state = frozenset()
            if op.get('result_var'):
                states[op['result_var'] + '.out_1'] = state
        for output, ref in flow.get('returns', {}).items():
            flow_outputs[call['result_var'] + '.' + output] = states.get(ref, frozenset())
    return issues
