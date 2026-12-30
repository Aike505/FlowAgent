"""Task-local interface adaptation for a semantically suitable operator."""
import ast
import importlib.util
import json
from pathlib import Path
import re
from uuid import uuid4

from flowagent.core.operator_bootstrap.operator_abstraction import _literal_return_ports, _parse_response
from flowagent.library.library_loader_local import _build_card, validate_operator_contract


def _public_card(card):
    return {key: card.get(key) for key in ('name', 'category', 'description', 'input_ports',
            'parameters', 'returns', 'missing_policy', 'limitations')}


def inferred_output_fields(selector, node):
    """Infer pandas groupby/agg output labels when the selected source exposes the pattern."""
    source = selector.all_operators.get(node.get('operator_name'), {}).get('source_code', '')
    params = node.get('suggested_params', {})
    groups = params.get('group_columns', params.get('group_cols'))
    functions = params.get('aggregations')
    if not source or not isinstance(groups, list) or not isinstance(functions, list):
        return []
    tree = ast.parse(source)
    calls = {n.func.attr for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
    if ({'groupby', 'agg', 'reset_index'} <= calls and 'rename' not in calls
            and all(isinstance(x, str) for x in groups + functions)):
        return groups + functions
    return []


def _check_adaptation(result, name, dependencies, selected, output_contract=None):
    temp_card, code = result['card'], result['code']
    if temp_card.get('name') != name:
        raise ValueError(f'临时算子名称必须严格为 {name}，实际为 {temp_card.get("name")}')
    tree = ast.parse(code)
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'execute')
    inputs, parameters = result['inputs'], result['parameters']
    required_inputs = {p['name'] for p in temp_card['input_ports'] if p.get('required', True)}
    required_params = {p['name'] for p in temp_card['parameters'] if not p.get('optional', False)}
    declared = {p['name'] for p in temp_card['input_ports']} | {p['name'] for p in temp_card['parameters']}
    arguments = {a.arg for a in function.args.posonlyargs + function.args.args + function.args.kwonlyargs}
    if declared != arguments or not required_inputs <= inputs.keys() or not required_params <= parameters.keys():
        raise ValueError('临时算子的卡片、代码和参数绑定不一致')
    if set(inputs) - {p['name'] for p in temp_card['input_ports']} or set(parameters) - {p['name'] for p in temp_card['parameters']}:
        raise ValueError('临时算子包含未声明的输入或参数')
    for binding in inputs.values():
        if not isinstance(binding, dict) or binding.get('step') not in dependencies:
            raise ValueError('临时算子输入必须引用实际的上游步骤')
        ports = selected[binding['step']].get('operator_card', {}).get('returns', {}).get('output_ports', [])
        if binding.get('port') not in {p.get('portId') for p in ports}:
            raise ValueError('临时算子输入引用了不存在的上游端口')
    if set(binding['step'] for binding in inputs.values()) != set(dependencies):
        raise ValueError('临时算子没有连接所有依赖步骤')
    for call in (n for n in ast.walk(function) if isinstance(n, ast.Call)):
        if isinstance(call.func, ast.Attribute) and call.func.attr in {'merge', 'join'}:
            keywords = {keyword.arg for keyword in call.keywords}
            if 'how' not in keywords:
                raise ValueError('表格合并需要明确连接方式')
            if 'validate' not in keywords and not temp_card.get('limitations'):
                raise ValueError('表格合并需要说明或检查重复键处理')
            for keyword in call.keywords:
                if keyword.arg in {'on', 'left_on', 'right_on'} and isinstance(keyword.value, ast.Constant):
                    raise ValueError('连接字段必须由参数提供，不能在算子代码中写死')
    if not temp_card.get('returns', {}).get('output_ports'):
        raise ValueError('临时算子没有声明输出端口')
    required_fields = {field for spec in (output_contract or {}).values()
                       for field in (spec.get('fields') or spec.get('available_fields') or [])}
    if required_fields:
        if not required_fields <= set(result.get('output_fields', [])):
            raise ValueError('output_fields 应声明实际输出并覆盖全局规划要求的字段')
    declared_ports = {port['portId'] for port in temp_card['returns']['output_ports']}
    returned_ports = _literal_return_ports(function)
    if not returned_ports or any(ports != declared_ports for ports in returned_ports):
        raise ValueError('临时算子代码与卡片的输出端口不一致或无法确认')
    return temp_card, code, inputs, parameters


def adapt_operator(selector, step, selected, candidate, library_dir, task_id, output_contract=None,
                   upstream_contracts=None):
    """Return a candidate adaptation; it is not executed or semantically verified."""
    dependencies = step['dependencies']
    upstream = upstream_contracts if upstream_contracts is not None else [
        {'step_id': sid, 'port': 'out_1', 'completed_operation': selected[sid]['intent'],
         'type': selected[sid].get('operator_card', {}).get('returns', {}).get('output_ports', [{}])[0].get('dataType', ''),
         'fields': inferred_output_fields(selector, selected[sid]), 'field_source': 'inferred'}
        for sid in dependencies]
    base_name = candidate['operator_name']
    base = selector.all_operators[base_name]
    card = _public_card(base['card'])
    context = json.dumps({'intent': step['intent'], 'upstream': upstream, 'base_card': card,
                          'required_final_outputs': output_contract},
                         ensure_ascii=False, default=str)
    assessment = _parse_response(selector.llm_caller.call(
        'Assess whether the base operator already performs the SAME core analytical operation as '
        'the requested step. Interface, format, number of inputs and alignment may differ. '
        'First identify the remaining mathematical operation after upstream completed_operation; '
        'do not require the base operator to repeat grouping, counting or other completed computations. '
        'If two already grouped inputs are aligned by an explicitly available key, joining them and applying '
        'the base numerical operation is an interface adjustment, not a new core computation. '
        'If the base selects labels for extreme values, attaching the corresponding existing values from '
        'the same input is output formatting; it does not change the selection computation. '
        'Assess whether the required operation matches, separately from unresolved interface details. '
        'A change in representation, input count or naming alone is not a change in core semantics. '
        'Consider whether a value-selection operation preserves row labels through its index; '
        'changing a table to a labeled series and formatting those labels can be interface adaptation. '
        'Do not assume labels survive unless the card explicitly says so. '
        'For this decision, an explicitly identified key-based join of already computed inputs is '
        'permitted interface alignment. A column-wise operation remains the same core operation '
        'after alignment; do not reject because the base code does not itself perform the join. '
        'If the core operation or required method differs or is unclear, reject. Return only JSON '
        '{"compatible":true or false,"reason":"brief semantic evidence"}.\n' + context))
    if assessment.get('compatible') is not True:
        return None, '母版算子的核心语义不匹配：' + str(assessment.get('reason', ''))

    name = 'temp_' + base_name
    prompt = f'''Adapt ONE selected operator to connect the stated upstream outputs. Preserve its core
analytical operation and statistical method; never implement a different capability. Adjust only the
interface and necessary data preparation, alignment or formatting. The source code is the selected
base operator, not permission to invent unseen upstream values. Each upstream input is already the
result of its completed_operation. Its fields are the ONLY columns available on that input; fields
used by an earlier operation are not necessarily present. Never repeat completed operations or
regroup an already aggregated input. Upstream fields are inferred or planned, not execution-verified.
If required input fields or their alignment are unknown, return cannot_adapt rather than inventing them.
The adapted operator MUST declare an
input port and binding for every upstream dependency. The port type MUST match the actual declared
upstream output type, not the base operator input type. If the upstream output is a DataFrame and
the base takes a Series, accept the DataFrame, select the value column by a parameter, and use a
separately parameterized label column as its index before applying the base operation. Preserve both
selected labels and corresponding input values when the requested output needs both. Never assume
a DataFrame argument is already a Series, and never hardcode task-specific column names.
Do not reject solely because an extra join is
needed; reject only if the original computation is semantically different or alignment is uncertain.
All task-specific input columns, join keys AND output column names must be named parameters,
declared consistently in the card, execute signature and returned parameter bindings. Never embed
task-specific field names as string literals in code, including in rename mappings, column selection,
DataFrame construction or assignments. The required output names belong in parameter values, not
in Python source. For example, use result.rename(columns={{input_column: output_column}}), with
both names supplied as parameters, rather than hardcoding either name in the rename mapping.
When required_final_outputs is present, the final output must implement its declared data fields;
set output-name parameters to the exact declared names, and do not invent missing computations.
Declare the final output_fields separately from input fields. Input column parameters must
refer to the corresponding upstream fields, while output column names must match required_final_outputs;
rename output columns when the input and required output names differ.
The returned value itself must actually contain those names: declaring output_fields alone
does not rename columns. Where a required field represents an upstream column with a different
physical name, explicitly rename it in the returned DataFrame and provide the output name as a
parameter. Do not claim output fields that are absent from the returned value.
Respect the original question and document any assumption in the card.
For joins explicitly set join keys, join mode, duplicate-key behavior and missing/zero handling in the card and inputs;
use pandas merge validation to enforce the declared duplicate-key behavior and make any assumptions
visible in limitations. Implement the card's missing_policy in code, including zero denominators.
when information is insufficient return {{"status":"cannot_adapt","reason":"..."}}.
Return JSON only: {{"status":"adapted","description":"...","card":{{"name":"{name}",
"category":"...","description":"...","input_ports":[{{"name":"...","data_type":"...","required":true}}],
"parameters":[{{"name":"...","type":"...","optional":false,"default":null,"description":"...","allowed_values":null}}],
"returns":{{"output_ports":[{{"portId":"out_1","dataType":"...","description":"..."}}]}},
"missing_policy":"...","limitations":[],"unverified_extensions":[]}},
"code":"complete Python module with execute and out_1", "output_fields":["..."], "inputs":{{"input_name":{{"step":1,"port":"out_1"}}}},
"parameters":{{"parameter_name":"value"}}}}. All upstream bindings must refer to the provided
dependency IDs and actual output ports. All arguments must be declared by the card and execute.
Do not execute or load files in generated code. Do not claim validation.
CONTEXT: {context}
BASE_CODE:\n{base['source_code']}
'''
    for attempt in range(2):
        raw = selector.llm_caller.call(prompt)
        try:
            result = _parse_response(raw)
            if result.get('status') != 'adapted':
                if not attempt:
                    prompt += ('\nPREVIOUS RESPONSE:\n' + raw + '\nReassess whether the stated obstacle is '
                               'just an explicitly permitted input adaptation. If alignment or semantics '
                               'remain genuinely uncertain, retain cannot_adapt and explain why.')
                    continue
                return None, str(result.get('reason', '模型未生成适配结果'))
            temp_card, code, inputs, parameters = _check_adaptation(result, name, dependencies, selected, output_contract)
            break
        except (ValueError, KeyError, TypeError, SyntaxError, StopIteration) as exc:
            if attempt:
                raise
            prompt += '\nPREVIOUS RESPONSE:\n' + raw + '\nREPAIR THE INTERFACE ERROR: ' + str(exc)

    scope = re.sub(r'[^A-Za-z0-9_-]+', '_', str(task_id)).strip('_') or 'task'
    folder = Path(library_dir) / 'temp_operator' / f'{scope}_{uuid4().hex[:8]}'
    (folder / 'cards').mkdir(parents=True)
    (folder / 'operators').mkdir()
    temp_card.update(base_operator=base_name, stage='adapted_unverified',
                     adaptation_description=result.get('description', ''))
    card_path, code_path = folder / 'cards' / f'{name}.json', folder / 'operators' / f'{name}.py'
    card_path.write_text(json.dumps(temp_card, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    code_path.write_text(code.rstrip() + '\n', encoding='utf-8')
    return {'name': name, 'card': str(card_path.resolve()), 'code': str(code_path.resolve()),
            'base_operator': base_name, 'status': 'pass', 'verification': 'unverified',
            'description': result.get('description', ''), 'semantic_reason': assessment.get('reason', ''),
            'inputs': inputs, 'parameters': parameters, 'output_fields': result.get('output_fields', [])}, ''


def load_temporary_operators(adaptations):
    """Load explicitly selected task-local cards and functions for a DSL executor."""
    operators = {}
    for item in adaptations:
        raw = json.loads(Path(item['card']).read_text(encoding='utf-8'))
        ports = raw['input_ports']
        metadata = {**raw, 'physical_category': raw['category'], 'physical_operator': item['name'],
                    'input_type': 'dataframe' if len(ports) == 1 and ports[0]['name'] == 'df'
                    else 'multi_dataframe', 'output_type': raw['returns']['output_ports'][0]['dataType']}
        card = {**raw, **_build_card(item['name'], metadata)}
        for parameter in card['parameter_schema']:
            if not parameter.get('optional', False):
                parameter.pop('default', None)
        spec = importlib.util.spec_from_file_location(item['name'], item['code'])
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        validate_operator_contract(item['name'], card, module.execute)
        operators[item['name']] = {'card': card, 'function': module.execute, 'category': card['category']}
    return operators
