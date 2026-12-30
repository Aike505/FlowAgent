"""Select independent ready capabilities in rounds using predicted upstream states."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import re

from flowagent.core.operator_retrieval import temporary_operator
from flowagent.core.task_planning.category_planner import CAPABILITY_FIELDS, CategoryPlanner


def _type_family(value):
    text = str(value).lower()
    if 'dataframe' in text or text == 'table':
        return 'dataframe'
    return next((name for name in ('series', 'ndarray', 'dict', 'list', 'pca', 'model',
                 'float', 'int', 'bool', 'str') if name in text), '')


def _incompatible(source, target):
    source, target = _type_family(source), _type_family(target)
    return source and target and source != target and {source, target} != {'model', 'pca'}


def _ports(node):
    return node.get('operator_card', {}).get('returns', {}).get('output_ports', [])


def _bind_arguments(step, node, selected, schema):
    """Resolve only known references, and gate dependent steps on valid bindings."""
    card = node.get('operator_card', {})
    ports = {port['name']: port for port in card.get('input_ports', [])}
    definitions = {p['name']: p for p in card.get('parameter_schema', card.get('parameters', []))}
    params = dict(node.get('suggested_params', {}))
    inputs = dict(node.get('input_bindings', {}))
    # Internally supplied bindings can omit an input when only one source exists.
    compatible_sources = {
        schema[name].get('source_artifact') or f'contract.{name}':
            schema[name].get('artifact_type', 'pd.DataFrame')
        for name in step.get('input_artifacts', []) if name in schema
    }
    dependencies = set(step['dependencies'])
    upstream = {f'step_{dep}.{port["portId"]}': (dep, port.get('dataType'))
                for dep in dependencies for port in _ports(selected[dep]) if port.get('portId')}
    if 'input_bindings' not in node and len(ports) == 1 and len(compatible_sources) + len(upstream) == 1:
        inputs = {next(iter(ports)): next(iter(compatible_sources or upstream))}
    if not card:
        return inputs, params, '', ''
    required = {name for name, spec in definitions.items()
                if spec.get('required') is True or spec.get('optional') is False}
    missing = required - params.keys()
    unknown = params.keys() - definitions.keys()
    blank = []
    for name in required & params.keys():
        value, spec = params[name], definitions[name]
        empty = value is None or value in ([], {}) or isinstance(value, str) and not value.strip()
        nullable = spec.get('nullable') or {'none', 'optional'} & set(
            re.findall(r'\w+', str(spec.get('type', '')).lower()))
        if empty and value not in (spec.get('allowed_values') or []) and not (value is None and nullable):
            blank.append(name)
    if missing or unknown or blank:
        return inputs, params, f'算子参数不符合卡片：缺少 {sorted(missing)}，未声明 {sorted(unknown)}，空值 {sorted(blank)}。', ''
    if inputs.keys() - ports.keys():
        return inputs, params, f'未声明的输入端口：{sorted(inputs.keys() - ports.keys())}。', ''
    used_dependencies = set()
    for name, ref in inputs.items():
        if not isinstance(ref, str) or ref not in compatible_sources and ref not in upstream:
            return inputs, params, f'输入 {name} 引用了不可用的产物：{ref!r}。', ''
        if ref in upstream:
            used_dependencies.add(upstream[ref][0])
    missing_ports = {name for name, p in ports.items() if p.get('required', True)} - inputs.keys()
    if missing_ports:
        return inputs, params, '', f'缺少所需输入端口：{sorted(missing_ports)}。'
    if dependencies - used_dependencies:
        if 'input_bindings' not in node and not inputs:
            return inputs, params, '', '上游公开输出不足以满足输入。'
        return inputs, params, f'输入未消费声明的依赖：{sorted(dependencies - used_dependencies)}。', ''
    for name, ref in inputs.items():
        source_type = upstream[ref][1] if ref in upstream else compatible_sources[ref]
        target = ports[name].get('data_type', ports[name].get('dataType'))
        if _incompatible(source_type, target):
            return inputs, params, '', f'输入 {name} 的类型不匹配：{ref} 为 {source_type}，需要 {target}。'
    return inputs, params, '', ''


def _decide_mismatch(selector, step, node, selected, remaining, goal, output_contract, proposals=(), *,
                     diagnostic="", table_schema=None, candidate_names=()):
    """Decide only on an actual interface mismatch; never execute operators."""
    context = {'goal': goal, 'current_step': step, 'candidate': node.get('operator_card', {}),
               'selected': [{'step_id': sid, 'operation': value.get('intent', ''),
                             'ports': _ports(value), 'inputs': value.get('input_bindings', {}),
                             'operator': value.get('operator_name'),
                             'parameters': value.get('suggested_params', {})}
                            for sid, value in selected.items()],
               'remaining_steps': remaining, 'output_contract': output_contract,
               'revision_proposals': proposals, 'diagnostic': diagnostic,
               'alternate_candidates': list(candidate_names),
               'declared_inputs': {name: {'fields': value.get('columns', []),
                                          'type': value.get('artifact_type', 'pd.DataFrame')}
                                   for name, value in (table_schema or {}).items()}}
    prompt = ('修订算子计划中的真实绑定或交付缺口。以诊断和端口声明为依据。\n'
              '核心计算正确且仅有表示差异时可以返回 adapt；'
              '如果缺少输入准备、结果提取、筛选等操作，或当前候选计算了错误指标，返回 replan。'
              '重规划时列出全部尚未确认的步骤。如果已选生产者做错了操作或破坏依赖，可在 '
              'invalidate_steps 指定撤回它，系统同时撤回其后继。保留独立的已选分支。'
              '保持每个有名交付物独立绑定到实际输出端口，不新增纯结果组装步骤。'
              '例如 DataFrame 到 Series 需要显式提取列；模型到统计指标需要结果提取。'
              '若需要补操作，必须在 remaining_steps 新增具有独立编号的步骤，并修改消费者的 dependencies。'
              '例如原步骤 1 需要一列 Series，但只有原表：先加入步骤 2「从原表提取该列」；'
              '步骤 1 的 dependencies 改为 [2]，input_artifacts 改为 []。'
              '禁止仅在 reason 解释缺口后返回原样的剩余步骤。'
              '无法安全调整则返回 stop。'
              '每个修订步骤同时给出 intent 和 capability；capability 用正向通用英文描述所需分析操作、输入和输出，不指定算子名；原始约束保留在 intent。'
              '不要假设字段存在或计算结果。返回 JSON：'
              '{"action":"adapt|replan|stop","reason":"依据","invalidate_steps":[],'
              '"remaining_steps":[{"step_id":1,"intent":"...","capability":"...","category_hints":["..."],'
              '"dependencies":[],"input_artifacts":[],"required_fields":[],"produced_fields":[],'
              '"expected_output":"...","preserves_input_fields":false}]}。\n'
              + json.dumps(context, ensure_ascii=False, default=str))
    from flowagent.core.operator_bootstrap.question_generation import parse_json
    return parse_json(selector.llm_caller.call(prompt))


def _interface_needs_adaptation(step, node, selected, output_contract=None):
    dependencies = step['dependencies']
    if not dependencies:
        return False
    ports = node.get('operator_card', {}).get('input_ports', [])
    bindings = node.get('input_bindings') or {}
    if len(dependencies) > 1 or len(ports) > 1:
        if not bindings:
            return True
        for port in ports:
            ref = bindings.get(port.get('name'))
            if ref is None and port.get('required', True):
                return True
            match = re.fullmatch(r'step_(\d+)\.(out_\d+)', str(ref))
            dep, output = (int(ref), 'out_1') if isinstance(ref, int) else (
                (int(match.group(1)), match.group(2)) if match else (None, None))
            source_ports = selected.get(dep, {}).get('operator_card', {}).get('returns', {}).get('output_ports', [])
            source = next((item.get('dataType') for item in source_ports if item.get('portId') == output), '')
            if _incompatible(source, port.get('data_type', port.get('dataType'))):
                return True
        return False
    upstream = selected[dependencies[0]].get('operator_card', {}).get('returns', {}).get('output_ports', [])
    if len(ports) != 1 or not upstream:
        return False
    return bool(_incompatible(upstream[0].get('dataType'), ports[0].get('data_type', ports[0].get('dataType'))))


def _bind_outputs(steps, selected, output_contract):
    output_bindings = {}
    output_errors = []
    if output_contract:
        terminal_ids = {step['step_id'] for step in steps} - {dep for step in steps for dep in step['dependencies']}
        for output_name, spec in output_contract.items():
            expected = set(spec.get('fields') or spec.get('available_fields') or [])
            explicit, candidates = [], []
            for sid, node in selected.items():
                ports = _ports(node)
                proposed = node.get('result_ports', {}).get(output_name)
                if proposed and proposed not in {port['portId'] for port in ports}:
                    output_errors.append(f'{output_name}: 步骤 {sid} 声明了不存在的输出端口 {proposed}')
                    continue
                for port in ports:
                    port_id = port['portId']
                    output_type = _type_family(port.get('dataType'))
                    kind = str(spec.get('kind') or '').lower()
                    if kind == 'scalar' and output_type not in {'float', 'int', 'bool', 'str'}:
                        continue
                    if kind in {'model', 'image', 'plot'}:
                        actual_type = str(port.get('dataType', '')).lower()
                        compatible = (output_type in {'pca', 'model'} if kind == 'model'
                                      else any(token in actual_type for token in ('plot', 'figure', 'image', 'path')))
                        if not compatible:
                            continue
                    fields = set(port.get('fields') or (
                        node.get('confirmed_fields', node.get('output_artifact_state', {}).get('available_fields', []))
                        if len(ports) == 1 else []))
                    if expected and output_type in {'model', 'pca'}:
                        continue
                    if len(expected) > 1 and (output_type in {'float', 'int', 'bool', 'str'}
                            or output_type == 'list' and not expected <= set(port.get('fields', []))):
                        continue
                    if expected and not expected <= fields:
                        # An explicitly named scalar port can provide one requested field.
                        if not (proposed == port_id and len(expected) == 1 and
                                output_type in {'float', 'int', 'bool', 'str'}):
                            continue
                    ref = f'step_{sid}.{port_id}'
                    if proposed == port_id:
                        explicit.append(ref)
                    elif sid in terminal_ids and len(ports) == 1:
                        candidates.append(ref)
            choices = explicit or (candidates if len(output_contract) == 1 else [])
            if len(choices) == 1:
                output_bindings[output_name] = choices[0]
            else:
                output_errors.append(f'{output_name}: 无法唯一确定覆盖所需字段的步骤输出')
        if output_bindings:
            by_id = {step['step_id']: step for step in steps}
            reachable = {int(ref.split('.')[0].split('_')[1]) for ref in output_bindings.values()}
            queue = list(reachable)
            while queue:
                current = queue.pop()
                for dep in by_id[current]['dependencies']:
                    if dep not in reachable:
                        reachable.add(dep)
                        queue.append(dep)
            disconnected = sorted(set(by_id) - reachable)
            if disconnected:
                output_errors.append(f'步骤 {disconnected} 无法到达任何最终输出')
    return output_bindings, output_errors


def select_incrementally(selector, capabilities, table_schema, table_context, goal, *,
                         library_dir=None, task_id='task', output_contract=None, max_replans=2,
                         runtime_artifacts=None, published_artifacts=None):
    """Plan against predicted states, or actual step outputs when runtime_artifacts is supplied."""
    from flowagent.core.execution.scheduler import observe_step
    from flowagent.core.table_summary import output_summaries
    values = dict(runtime_artifacts or {})
    observed = runtime_artifacts is not None
    steps = CategoryPlanner.selection_steps(deepcopy(capabilities))
    for step in steps:
        step['output_contract'] = output_contract or {}
        step['task_goal'] = goal
    pending = {step["step_id"]: step for step in steps}
    selected = {}
    rejected = {}
    failures = {}
    temporary = {}
    revisions = []
    retrieval_rounds = []
    replan_count = 0
    terminal_ids = set(pending) - {dependency for step in steps for dependency in step['dependencies']}
    def decide(step, node, diagnostic, proposals=(), candidate_names=(), *, adapt=False):
        nonlocal replan_count
        if not getattr(selector, 'llm_caller', None) or (not adapt and replan_count >= max_replans):
            return {}
        if not adapt:
            replan_count += 1
        try:
            decision = _decide_mismatch(selector, step, node, selected,
                                        [item for item in steps if item['step_id'] not in selected],
                                        goal, output_contract, proposals, diagnostic=diagnostic,
                                        table_schema=table_schema, candidate_names=candidate_names)
        except (ValueError, TypeError) as exc:
            revisions.append({'step_id': step.get('step_id'), 'action': 'stop',
                              'diagnostic': diagnostic, 'reason': str(exc)})
            return {}
        return decision if isinstance(decision, dict) else {}

    def revise(decision, trigger, diagnostic):
        nonlocal steps, pending, terminal_ids
        roots = decision.get('invalidate_steps', [])
        revised = decision.get('remaining_steps')
        if not isinstance(roots, list) or any(type(sid) is not int or sid not in selected for sid in roots):
            return False
        if not isinstance(revised, list) or not revised:
            return False
        try:
            revised = CategoryPlanner.selection_steps(revised)
            ids = [step['step_id'] for step in revised]
            removed = set(roots)
            for step in steps:
                if removed.intersection(step['dependencies']):
                    removed.add(step['step_id'])
            kept = set(selected) - removed
            remaining = {step['step_id']: set(step['dependencies']) for step in revised}
        except (KeyError, TypeError, IndexError):
            return False
        if any(type(sid) is not int or sid <= 0 for sid in ids) or len(remaining) != len(ids) or kept.intersection(ids):
            return False
        ordered = []
        while remaining:
            ready_ids = [sid for sid, deps in remaining.items() if deps <= kept.union(ordered)]
            if not ready_ids:
                return False
            for sid in ready_ids:
                ordered.append(sid)
                remaining.pop(sid)
        by_id = {step['step_id']: step for step in revised}
        for step in revised:
            step.update(output_contract=output_contract or {}, task_goal=goal)
        def capability_shape(items):
            return [{key: item.get(key) for key in CAPABILITY_FIELDS} for item in items]

        if not removed and capability_shape(revised) == capability_shape(
                [step for step in steps if step['step_id'] not in kept]):
            revisions.append({'step_id': trigger, 'action': 'retain', 'diagnostic': diagnostic,
                              'reason': '修订未改变算子步骤、输入来源或依赖关系。'})
            return False
        steps = [step for step in steps if step['step_id'] in kept] + [by_id[sid] for sid in ordered]
        pending = {sid: by_id[sid] for sid in ordered}
        for sid in removed:
            selected.pop(sid, None)
            for ref in list(values):
                if ref.startswith(f"step_{sid}."):
                    values.pop(ref)
        failures.clear()
        rejected.clear()
        terminal_ids = {step['step_id'] for step in steps} - {dep for step in steps for dep in step['dependencies']}
        revisions.append({'step_id': trigger, 'action': 'replan', 'diagnostic': diagnostic,
                          'reason': decision.get('reason', ''), 'invalidated_steps': sorted(removed),
                          'remaining_steps': revised})
        return True

    while True:
        if not pending:
            _, output_errors = _bind_outputs(steps, selected, output_contract)
            if output_errors and not failures:
                diagnostic = '最终交付缺口：' + '；'.join(output_errors)
                decision = decide({}, {}, diagnostic)
                if decision.get('action') == 'replan' and revise(decision, None, diagnostic):
                    continue
            break
        ready = [step for step in pending.values()
                 if all(dependency in selected for dependency in step["dependencies"])]
        if not ready:
            failures.update({sid: ("blocked", "上游步骤未完成，无法确定本步骤的输入和参数。") for sid in pending})
            break
        prior = [step for step in steps if step["step_id"] in selected]
        bindings = {sid: {"operator_name": node["operator_name"],
                          "suggested_params": node.get("suggested_params", {}),
                          "input_bindings": node.get("input_bindings", {}),
                          "result_ports": node.get("result_ports", {}),
                          **({k: node[k] for k in ("output_artifact_state", "table_summaries", "summary_observed") if k in node})}
                    for sid, node in selected.items()}
        selector.card_grounded_only = True
        plan = selector.select_operators(prior + ready, table_context, table_schema,
                                         forced_bindings=bindings)
        by_id = {node["step_id"]: node for node in plan}
        diagnostics = {item.get("step_id"): item for item in selector.last_failures}
        grounding = {int(item["capability_id"][1:]): item for item in selector.last_grounding_results
                     if str(item.get("capability_id", "")).startswith("C")}
        retrieval_rounds.append({'ready_steps': [step['step_id'] for step in ready],
                                 'grounding': [deepcopy(grounding[sid]) for sid in grounding
                                               if sid in {step['step_id'] for step in ready}]})
        proposals = getattr(selector, 'last_plan_revisions', [])
        if proposals:
            step = next((item for item in ready if item['step_id'] == proposals[0].get('anchor_step_id')), ready[0])
            sid = step['step_id']
            diagnostic = '候选选择提出步骤调整建议。'
            decision = decide(step, by_id.get(sid, {}), diagnostic, proposals,
                              grounding.get(sid, {}).get('candidates', []))
            if decision.get('action') == 'replan' and revise(decision, sid, diagnostic):
                continue
        for step in ready:
            sid = step["step_id"]
            pending.pop(sid)
            if sid in by_id:
                node = by_id[sid]
                inputs, params, error, gap = _bind_arguments(step, node, selected, table_schema)
                node = {**node, 'input_bindings': inputs, 'suggested_params': params}
                reason = str(grounding.get(sid, {}).get("selection_reason") or "")
                if re.search(r"不适用|不支持|无法完成|cannot perform|not suitable|does not support", reason, re.I):
                    failures[sid] = ("no_match", f"候选算子 {node['operator_name']} 的选择说明指出其不支持该步骤。")
                elif error or gap:
                    rejected[sid] = node
                    detail = error or gap
                    may_adapt = bool(gap and library_dir is not None and step['dependencies'])
                    pending[sid] = step
                    decision = decide(step, node, detail, candidate_names=grounding.get(sid, {}).get('candidates', []),
                                      adapt=may_adapt)
                    action = decision.get('action')
                    if action == 'replan' and (not may_adapt or replan_count < max_replans):
                        if may_adapt:
                            replan_count += 1
                        if revise(decision, sid, detail):
                            break
                    pending.pop(sid)
                    if not may_adapt or not action:
                        failures[sid] = ("parameter_error", detail)
                        continue
                    revisions.append({'step_id': sid, 'action': action, 'diagnostic': detail,
                                      'reason': decision.get('reason', '')})
                    if action != 'adapt':
                        failures[sid] = ('no_match', f"需重新规划或重新召回：{decision.get('reason', '无法安全适配')}")
                        continue
                    upstream_contracts = []
                    for dependency in step['dependencies']:
                        previous = next(item for item in steps if item['step_id'] == dependency)
                        upstream_node = selected[dependency]
                        ports = upstream_node.get('operator_card', {}).get('returns', {}).get('output_ports', [])
                        inferred = temporary_operator.inferred_output_fields(selector, upstream_node)
                        planned = previous.get('produced_fields', [])
                        upstream_contracts.append({
                            'step_id': dependency,
                            'port': ports[0].get('portId', 'out_1') if ports else 'out_1',
                            'type': ports[0].get('dataType', '') if ports else '',
                            'fields': inferred or planned,
                            'field_source': 'inferred' if inferred else 'planned' if planned else 'unknown',
                            'completed_operation': previous['intent'],
                        })
                    try:
                        adaptation, error = temporary_operator.adapt_operator(selector, step, selected, node, library_dir, task_id,
                                                          output_contract if sid in terminal_ids else None,
                                                          upstream_contracts)
                    except Exception as exc:
                        adaptation, error = None, f'{type(exc).__name__}: {exc}'
                    if not adaptation:
                        failures[sid] = ("parameter_error", f"临时适配未完成：{error}")
                        continue
                    adapted_card = json.loads(Path(adaptation['card']).read_text(encoding='utf-8'))
                    name = adaptation['name']
                    temporary[name] = selector.all_operators.get(name)
                    selector.all_operators[name] = {'card': adapted_card, 'category': adapted_card['category'],
                                                   'source_code': Path(adaptation['code']).read_text(encoding='utf-8')}
                    node = {**node, 'operator_name': name, 'operator_card': adapted_card,
                            'suggested_params': adaptation['parameters'],
                            'output_artifact_state': {'available_fields': adaptation.get('output_fields') or [value for key, value in adaptation['parameters'].items()
                                if key in {'result_column', 'join_key'} and isinstance(value, str)]},
                            'input_bindings': {key: f"step_{ref['step']}.{ref['port']}"
                                               for key, ref in adaptation['inputs'].items()},
                            'adaptation': {key: value for key, value in adaptation.items()
                                           if key not in {'name', 'inputs', 'parameters', 'output_fields'}}}
                    _, _, error, gap = _bind_arguments(step, node, selected, table_schema)
                    if error or gap:
                        rejected[sid] = node
                        failures[sid] = ("parameter_error", error or gap)
                    else:
                        selected[sid] = node
                else:
                    selected[sid] = node
            else:
                diagnostic = diagnostics.get(sid, {})
                detail = diagnostic.get('reason') or diagnostic.get('missing_fields') or diagnostic.get('type', 'selection_incomplete')
                pending[sid] = step
                decision = decide(step, {}, str(detail), candidate_names=diagnostic.get('candidates', []))
                if decision.get('action') == 'replan' and revise(decision, sid, str(detail)):
                    break
                pending.pop(sid)
                failures[sid] = ("no_match", f"没有确定可用算子或参数：{detail}。")
            if sid in selected and hasattr(selector, 'all_operators'):
                node = selected[sid]
                if "table_summaries" not in node:
                    node["table_summaries"] = output_summaries(node, step, table_schema, list(selected.values()))
                node["predicted_summaries"] = node["table_summaries"]
                if observed:
                    try:
                        if node.get("adaptation"):
                            from flowagent.core.operator_retrieval.temporary_operator import load_temporary_operators
                            selector.all_operators.update(load_temporary_operators(
                                [{"name": node["operator_name"], **node["adaptation"]}]))
                        observe_step(selector.all_operators, node, values)
                    except Exception as exc:
                        rejected[sid] = selected.pop(sid)
                        failures[sid] = ("execution_error", f"{type(exc).__name__}: {exc}")
                        continue
                    actual = node["output_artifact_state"].get("available_fields", [])
                else:
                    actual = temporary_operator.inferred_output_fields(selector, node)
                if actual:
                    selected[sid]['confirmed_fields'] = actual
                planned = step.get('produced_fields', [])
                if actual and len(actual) == len(planned) and actual[:-1] == planned[:-1]:
                    renamed = {old: new for old, new in zip(planned, actual) if old != new}
                    if renamed:
                        step['produced_fields'] = actual
                        for downstream in pending.values():
                            if sid not in downstream['dependencies']:
                                continue
                            other_fields = {field for other in steps if other['step_id'] in downstream['dependencies']
                                            and other['step_id'] != sid for field in other.get('produced_fields', [])}
                            downstream['required_fields'] = [renamed.get(field, field) if field not in other_fields else field
                                                             for field in downstream.get('required_fields', [])]
                        revisions.append({'step_id': sid, 'reason': '根据所选算子的输出推断更新下游字段引用',
                                          'fields': renamed, 'verification': 'unverified'})
    result_steps = []
    for step in steps:
        sid = step["step_id"]
        node = selected.get(sid, rejected.get(sid, {}))
        status, reason = failures.get(sid, ("pass", ""))
        inputs = node.get("input_bindings", {})
        params = node.get("suggested_params", {})
        if status == "pass":
            reason = f"选择 {node['operator_name']}，参数：{params}。"
        output = node.get("output_artifact_state", {})
        output_ports = _ports(node)
        inferred_fields = temporary_operator.inferred_output_fields(selector, node) if hasattr(selector, 'all_operators') else []
        result_step = {"step_id": sid, "intent": step["intent"], "status": status,
            "reason": reason, "dependencies": step["dependencies"], "operator": node.get("operator_name"),
            "inputs": inputs, "parameters": params,
            "selection_reason": node.get("selection_reason", ""),
            "selection_reason_source": node.get("selection_reason_source", ""),
            "parameter_reason": node.get("parameter_reason", {}),
            "parameter_reason_source": node.get("parameter_reason_source", ""),
            "predicted_output": {"type": output_ports[0].get("dataType", "") if output_ports else "",
                                 "fields": inferred_fields or list(output.get("available_fields", []))}}
        result_step["predicted_summaries"] = node.get("predicted_summaries", node.get("table_summaries", {}))
        if node.get("summary_observed"):
            result_step["observed_summaries"] = node["table_summaries"]
        if node.get('adaptation'):
            result_step['adaptation'] = node['adaptation']
            if status == 'pass':
                result_step['reason'] = f"已生成临时算子 {node['operator_name']} 并绑定输入和参数。"
        result_steps.append(result_step)
    output_bindings, output_errors = _bind_outputs(steps, selected, output_contract)
    output_summaries_by_name = {}
    for name, ref in output_bindings.items():
        step_ref, port = ref.split(".", 1)
        node = selected[int(step_ref.split("_")[1])]
        summary = node.get("table_summaries", {}).get(port)
        if summary is not None:
            output_summaries_by_name[name] = summary
        if observed and published_artifacts is not None and ref in values:
            published_artifacts[name] = values[ref]
    for name, previous in temporary.items():
        if previous is None:
            selector.all_operators.pop(name, None)
        else:
            selector.all_operators[name] = previous
    return {"status": "unverified" if failures or output_errors else "pass", "steps": result_steps,
            "output_bindings": output_bindings, "output_errors": output_errors, "revisions": revisions,
            "retrieval_rounds": retrieval_rounds, "output_summaries": output_summaries_by_name,
            "state_mode": "observed" if observed else "predicted"}
