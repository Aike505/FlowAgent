"""Abstract sample programs into unverified reusable operator candidates."""
import argparse
import ast
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import re
import shutil
import tempfile
import time

import json5

from .code_generation import _write_json


def _rename_with_retry(source, destination):
    """Retry brief Windows file locks while preserving the staged candidate."""
    for attempt in range(6):
        try:
            source.rename(destination)
            return
        except PermissionError as exc:
            if getattr(exc, 'winerror', None) != 5 or attempt == 5:
                raise
            time.sleep(0.1 * (attempt + 1))


def _examples():
    """Small complete examples illustrate binding as well as card/code shape."""
    def port(name, dtype):
        return {'name': name, 'data_type': dtype, 'required': True}
    def param(name, dtype, optional, default, description, allowed=None):
        return {'name': name, 'type': dtype, 'optional': optional, 'default': default,
                'description': description, 'allowed_values': allowed}
    def card(name, description, parameters, output_type, extensions):
        return {'name': name, 'category': 'descriptive_statistics', 'description': description,
                'input_ports': [port('df', 'pd.DataFrame')], 'parameters': parameters,
                'returns': {'output_ports': [{'portId': 'out_1', 'dataType': output_type,
                                             'description': 'Computed output'}]},
                'missing_policy': 'Omit rows with missing relevant values', 'limitations': [],
                'unverified_extensions': extensions}
    summary_card = card('summarize_columns', 'Compute mean and median for numeric columns',
                        [param('columns', 'str | list[str]', False, None, 'One or more columns')],
                        'dict', ['Multiple columns and median must be verified separately'])
    summary_card['returns']['output_ports'].append(
        {'portId': 'out_2', 'dataType': 'dict', 'description': 'Median for each column'})
    statistics = {
        'operators': [{'card': summary_card,
            'code': 'import pandas as pd\n\ndef _columns(value):\n    return [value] if isinstance(value, str) else value\n\ndef execute(df, columns, **kwargs):\n    values = df[_columns(columns)].apply(pd.to_numeric, errors="coerce")\n    return {"out_1": values.mean().to_dict(), "out_2": values.median().to_dict()}\n'}],
        'steps': [{'id': 'step_1', 'operator': 'summarize_columns',
                   'inputs': {'df': {'table': 'example_table'}},
                   'parameters': {'columns': 'amount'}}],
        'outputs': {'mean': {'step': 'step_1', 'port': 'out_1', 'path': ['amount']},
                    'median': {'step': 'step_1', 'port': 'out_2', 'path': ['amount']}}}
    chart = {
        'operators': [{'card': card('bar_chart', 'Create a bar chart with optional value labels',
            [param('x_column', 'str', False, None, 'Category column'),
             param('y_column', 'str', False, None, 'Numeric column'),
             param('show_values', 'bool', True, False, 'Show bar values')],
            'matplotlib.figure.Figure', ['Value label option must be verified separately']),
            'code': 'import matplotlib.pyplot as plt\n\ndef execute(df, x_column, y_column, show_values=False, **kwargs):\n    fig, ax = plt.subplots()\n    bars = ax.bar(df[x_column], df[y_column])\n    if show_values:\n        ax.bar_label(bars)\n    return {"out_1": fig}\n'}],
        'steps': [{'id': 'step_1', 'operator': 'bar_chart',
                   'inputs': {'df': {'table': 'example_table'}},
                   'parameters': {'x_column': 'category', 'y_column': 'amount', 'show_values': False}}],
        'outputs': {'chart': {'step': 'step_1', 'port': 'out_1', 'path': []}}}
    chart['operators'][0]['card']['category'] = 'visualization'
    return [statistics, chart]


def _parse_response(text):
    """Parse strict JSON first, then JSON5; never execute model text."""
    text = text.strip()
    if text.startswith('```') and text.endswith('```'):
        text = '\n'.join(text.splitlines()[1:-1])
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return json5.loads(text)


def _prompt(group, question, source):
    context = {key: question[key] for key in
               ('id', 'question', 'tables', 'columns', 'constraints', 'answer_schema', 'requirements_coverage') if key in question}
    if 'answer' in question.get('execution', {}):
        context['candidate_answer'] = question['execution']['answer']
    question_json = json.dumps(context, ensure_ascii=False)
    examples_json = json.dumps(_examples(), ensure_ascii=False)
    return f'''Abstract the sample Python solution into reusable analysis operators and a composition.
Return only JSON: {{"operators":[{{"card":{{...}},"code":"..."}}],"steps":[...],"output_mode":"fields","outputs":{{...}},
"requirements_coverage":[{{"requirement":"requested outcome","steps":["step_1"],"output":"actual output key or step port","status":"covered"}}]}}.
For every requirement in the original question, identify the composition steps and final output or
artifact that implement it. Include dynamic groups and charts. If the source code omits a requested
outcome, record it as missing; never claim the composition covers an outcome absent from the source.
The output must identify actual answer keys or step ports; never copy placeholders from this schema.
Coverage is a model self-report and does not establish execution or correctness.
Give each operator one coherent, reusable responsibility with a clear semantic boundary. Decompose
separately meaningful transformations into explicit ordered steps instead of hiding unrelated work
inside an operator. This applies even when the source chains independent transformations in one
expression: one source expression can require multiple operators and composition steps. Preserve the
exact ordering, data shape, columns, index, missing-value behavior,
and output of the source. A name and description must accurately describe every behavior it performs;
never silently introduce unrelated transformations. Choose names based on the operation AND its input
and output types; operations on different kinds of data or with different output contracts need distinct
names. Reuse the same generic name for equivalent behavior. Preserve established statistical and machine
learning methods as coherent operations rather than breaking them into trivial implementation steps.
Select a specific descriptive category according to the actual function, avoiding a catch-all category
when a more informative category applies. Prefer descriptive lowercase snake_case names throughout the
card, signatures and bindings. Parameterize
source-specific fields, values and paths; keep source choices in composition parameters only.
Do not use business-specific names, output-key suffixes, column names or category values as operator
names, fixed output logic or defaults. Expose generic column, group, positive-value and result-name
parameters when needed; keep the source-specific choices in the composition bindings.
Add useful optional parameters and explicit missing/type handling where appropriate without inventing
domain assumptions. List behavior absent from SOURCE_CODE in unverified_extensions. Prefer readable
code without unnecessary validation or try-except. The candidate answer is not verified gold.
First faithfully preserve SOURCE_CODE calculations, missing-value handling, naming and the complete
returned answer including dynamically constructed key spelling, capitalization, prefixes and suffixes;
check the resulting keys against candidate_answer, without hardcoding answer values. A textual lambda
is a string, not an executable callable: represent filtering predicates with explicit parameters and
implement the comparison in operator code, or bind a real supported callable without serializing it.
Never pass a string representation of code to a pandas callable operation. Only then extend general functionality. Do not drop extra
candidate_answer keys merely because answer_schema omits them. Card output dataType must describe
the actual value and be compatible with downstream input data_type. A dict is not a Series or
DataFrame: use explicit extraction operators or separate output ports. Every allowed_values entry
and every actual step parameter choice must be implemented by execute; default and card must match.
Derived answers such as differences and ratios need actual calculation, never just an input binding.
Each code string is a complete Python module with imports, optional helper functions and one top-level
execute with named input ports and named parameters matching its card. Optional **kwargs is allowed.
MANDATORY CARD/CODE/COMPOSITION CONTRACT:
1. Each card.name exactly matches every step.operator that invokes it; use generic snake_case names.
2. The union of card.input_ports[].name and card.parameters[].name must equal the names in the execute
   signature, excluding **kwargs. Every required input (required=true) and parameter (optional=false)
   has NO Python default. Every optional input or parameter has a Python default; for optional
   parameters the Python default exactly equals card.parameters[].default. Do not mark an argument
   required in the card while giving it a default in code, or optional while omitting the default.
3. List every explicit argument exactly once; keep card and code names and number of arguments the
   same. allowed_values must include the default and every literal used by steps, and the code must
   implement every allowed choice. Use null if no finite allowed list is known.
4. A card must declare every output port returned by execute, in every branch, and no extra port.
   Port count and IDs are identical in card returns.output_ports, all Python return dicts, every
   downstream binding and outputs. Start with out_1; use out_2, out_3 for further ports.
   Names like encoded_df are allowed as local Python variable names or descriptions, never as portId
   or return-dict keys. Example: encoded_df = ...; return {{"out_1": encoded_df}}.
5. Ensure the declared output dataType matches the actual value and the downstream input data_type.
   Do not pass a dictionary as a Series or DataFrame. Use a separate operator to extract a dict value
   or explicit separate output ports. Do not invent field names or assume a Series is a DataFrame.
Before responding, cross-check the full contract for EACH operator and EACH step, including defaults,
allowed choices, all return branches, the exact out_N references, and original code semantics.
COMPOSITION AND DATA SHAPE RULES:
- Carry the actual DataFrame, Series, scalar, dictionary, index and column shapes across each step.
  A grouped result may have a MultiIndex or duplicate labels: loc[i, col] can be a Series. Before
  converting to float, compute the intended scalar using the source operation and explicit column
  selection; never silently pick an arbitrary element or replace the source calculation.
- Bundle parameters must be JSON values or step/port references. Do not treat a string containing
  code as an executable expression or introduce callable arguments without an actual source need.
- Check each step's literal parameter type against BOTH its card type and execute usage; a float
  dictionary key must not be declared as a string, and booleans must remain JSON booleans.
- Preserve every source result field, including dynamically observed groups. For example, if the
  source uses f"{{sex}}_class_{{pclass}}_{{metric}}", preserve the literal "_class_" in every generated
  key and bind the final answer to those exact keys. Prefer output_mode="whole" when the final
  port already returns the complete source result dictionary; do not list only sample schema keys.
- If source results are insufficient to prove broader behavior, record the extension as unverified;
  do not add extra steps that are unrelated to the source answer.
Return a dictionary with port IDs out_1, out_2, etc.; out_1 is mandatory. The card's
returns.output_ports[].portId, execute return dictionary keys, subsequent step references, and final
output bindings must use identical names. For example card ports ["out_1", "out_2"], Python return
{{"out_1": means, "out_2": medians}}, downstream input {{"step":"step_1","port":"out_2"}}.
Never use semantic names such as mean_value or filtered_table as port IDs.
Each card requires name, category, description, input_ports (list of {{name,data_type,required}}),
parameters (list of {{name,type,optional,default,description,allowed_values}}),
returns:{{output_ports:[{{portId,dataType,description}}]}}, missing_policy, limitations (list),
unverified_extensions (list). Use JSON null for unspecified allowed_values.
Each step is {{id,operator,inputs,parameters}}. Bind input ports to {{"table":"<exact table ID>"}} or
{{"step":"step_1","port":"out_1"}}; steps reference earlier steps only. For a parameter
whose value comes from an earlier result, use {{"step":"step_1","port":"out_1"}} rather than
inventing a literal value; all such references must point to declared earlier output ports.
Input ports bind only to a table or an earlier step output, never to a literal. Declare source literals,
including field names, numeric settings, and other fixed values, as parameters and put their JSON values
in the step's parameters. Do not place literal values or field names in step.inputs.
A table binding supplies the table itself as a DataFrame, not the source program's table dictionary;
do not add an operator that indexes a DataFrame as if it were that dictionary. When a return is a
dictionary, describe it as such and explicitly extract the necessary value before a scalar operation.
An intermediate input binding has exactly step and port keys; path is only supported for final outputs.
Use an explicit reusable extraction step when an intermediate result requires accessing a nested value.
Use output_mode="whole" and outputs={{"step":"step_1","port":"out_1","path":[]}} when the port
already contains the complete answer dict, including dynamic keys. Otherwise use output_mode="fields"
and outputs mapping each complete candidate answer field to {{"step":"step_1","port":"out_1","path":["key"]}}.
Use JSON numbers, not strings, for numeric dict keys in paths. Do not invent data or claim verification.
Complete examples (illustrative only; do not reuse their table IDs or data):
{examples_json}
QUESTION:
{question_json}
SOURCE_CODE:
{source}
'''


def _identifier(value):
    return isinstance(value, str) and re.fullmatch(r'[a-z][a-z0-9_]*', value) is not None


def _normalize_literal_inputs(result, table_ids):
    """Move literal-valued input bindings into parameters, preserving signatures."""
    for item in result['operators']:
        card = item['card']
        steps = [step for step in result['steps'] if step['operator'] == card['name']]
        for port in list(card['input_ports']):
            name = port['name']
            values = [step['inputs'][name] for step in steps if name in step['inputs']]
            literals = [value for value in values if (isinstance(value, str) and value not in table_ids)
                        or isinstance(value, (int, float, bool))]
            scalar_types = {'str', 'string', 'int', 'float', 'bool', 'number'}
            if not literals or not port.get('required', True) or str(port['data_type']).lower() not in scalar_types:
                continue
            if any(isinstance(value, dict) and 'table' in value for value in values):
                continue
            card['input_ports'].remove(port)
            card['parameters'].append({'name': name, 'type': port['data_type'], 'optional': False,
                                       'default': None, 'description': port.get('description', name),
                                       'allowed_values': None})
            for step in steps:
                if name in step['inputs']:
                    step['parameters'][name] = step['inputs'].pop(name)


def _literal_return_ports(function):
    """Inspect literal return dictionaries in execute, excluding nested helpers."""
    found = []
    class Visitor(ast.NodeVisitor):
        def visit_FunctionDef(self, node):
            if node is function:
                self.generic_visit(node)

        def visit_AsyncFunctionDef(self, node):
            return

        def visit_Lambda(self, node):
            return

        def visit_Return(self, node):
            if isinstance(node.value, ast.Dict) and all(isinstance(k, ast.Constant) and isinstance(k.value, str) for k in node.value.keys):
                found.append({k.value for k in node.value.keys})
    Visitor().visit(function)
    return found


class ContractError(ValueError):
    def __init__(self, message, operator=None, field=None, step=None):
        super().__init__(message)
        self.detail = {'message': message, 'operator': operator, 'field': field, 'step': step}


def check_operator_interface(card, code):
    """Report interfaces whose return ports cannot be established statically."""
    function = next(node for node in ast.parse(code).body
                    if isinstance(node, ast.FunctionDef) and node.name == 'execute')
    if not _literal_return_ports(function):
        return [{'operator': card['name'], 'field': 'returns',
                 'message': 'Return ports could not be established statically'}]
    return []


def check_parameter_contract(card, code, steps):
    """Check declared finite sets and simple equality branches without executing code."""
    name = card['name']
    tree = ast.parse(code)
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'execute')
    for param in card['parameters']:
        allowed = param.get('allowed_values')
        if allowed is None:
            continue
        if not isinstance(allowed, list) or not allowed:
            raise ContractError(f"{name}.{param['name']} allowed_values must be a nonempty list or null", name, param['name'])
        if param.get('optional') and param.get('default') is not None and param['default'] not in allowed:
            raise ContractError(f"{name}.{param['name']} default is outside allowed_values", name, param['name'])
        for step in steps:
            if step['operator'] != name or param['name'] not in step['parameters']:
                continue
            val = step['parameters'][param['name']]
            if isinstance(val, dict) and set(val) == {'step', 'port'}:
                continue
            if val not in allowed:
                raise ContractError(f"{step['id']} {name}.{param['name']} value {val!r} is outside allowed_values {allowed!r}", name, param['name'], step['id'])
        # Only a complete if/elif chain with an unconditional terminal raise is
        # treated as a finite implementation; all other code remains unverified.
        elif_nodes = {id(n.orelse[0]) for n in ast.walk(function)
                      if isinstance(n, ast.If) and len(n.orelse) == 1 and isinstance(n.orelse[0], ast.If)}
        for node in ast.walk(function):
            if not isinstance(node, ast.If) or not node.orelse:
                continue
            if id(node) in elif_nodes:
                continue
            choices, current = [], node
            while isinstance(current, ast.If):
                test = current.test
                if not (isinstance(test, ast.Compare) and isinstance(test.left, ast.Name)
                        and test.left.id == param['name'] and len(test.ops) == 1
                        and isinstance(test.ops[0], ast.Eq) and isinstance(test.comparators[0], ast.Constant)):
                    break
                choices.append(test.comparators[0].value)
                current = current.orelse[0] if len(current.orelse) == 1 else None
            if isinstance(current, ast.Raise) and any(v not in choices for v in allowed):
                raise ContractError(f"{name}.{param['name']} allowed_values include values missing from implemented branches {choices!r}", name, param['name'])


def _type_family(value):
    value = str(value).strip().lower().replace(' ', '')
    aliases = {'pd.dataframe': 'dataframe', 'pandas.dataframe': 'dataframe', 'dataframe': 'dataframe',
               'pd.series': 'series', 'pandas.series': 'series', 'series': 'series',
               'dict': 'dict', 'dictionary': 'dict', 'list': 'list'}
    return aliases.get(value)


def check_composition_bindings(value, ops):
    warnings, steps = [], {}
    declared = set(ops)
    used = {step['operator'] for step in value['steps']}
    if declared != used:
        raise ContractError(f'Operator list and steps differ: declared={sorted(declared)}, used={sorted(used)}', field='steps')
    for step in value['steps']:
        consumer = ops[step['operator']]['card']
        inputs = {p['name']: p for p in consumer['input_ports']}
        for name, ref in step['inputs'].items():
            if 'step' not in ref:
                continue
            producer = steps[ref['step']]
            port = next(p for p in producer['returns']['output_ports'] if p['portId'] == ref['port'])
            source, target = _type_family(port.get('dataType')), _type_family(inputs[name].get('data_type'))
            if source and target and source != target:
                raise ContractError(f"{step['id']}.{name} incompatible types: {port['dataType']} -> {inputs[name]['data_type']}", step['operator'], name, step['id'])
            if not source or not target:
                warnings.append({'operator': step['operator'], 'field': name, 'step': step['id'],
                                 'message': 'Port compatibility could not be established statically'})
        steps[step['id']] = consumer
    return warnings


def check_answer_bindings(value, question, steps):
    mode = value.get('output_mode', 'fields')
    if mode not in {'fields', 'whole'}:
        raise ContractError(f'Invalid output_mode: {mode}', field='output_mode')
    outputs = value['outputs']
    if mode == 'fields':
        if not set(question.get('answer_schema', {})) <= set(outputs):
            raise ContractError('Output bindings must include answer_schema fields', field='outputs')
        bindings = outputs.values()
    else:
        bindings = [outputs]
    for ref in bindings:
        if ref['step'] not in steps or ref['port'] not in steps[ref['step']] or not isinstance(ref['path'], list):
            raise ContractError('Invalid final output binding', field='outputs')


def validate_candidate(value, question):
    """Check bindings and declared signatures, without executing candidate code."""
    ops = {}
    for item in value['operators']:
        card, code = item['card'], item['code']
        name = card['name']
        if not _identifier(name) or name in ops:
            raise ValueError(f'Invalid or duplicate operator name: {name}')
        for key in ('category', 'description', 'missing_policy', 'limitations', 'unverified_extensions'):
            if key not in card:
                raise ValueError(f'{name} missing card field {key}')
        inputs, params = card['input_ports'], card['parameters']
        for port in inputs:
            if not {'name', 'data_type', 'required'} <= port.keys():
                raise ValueError(f'{name} input port lacks required fields')
        for param in params:
            if not {'name', 'type', 'optional', 'default', 'description', 'allowed_values'} <= param.keys():
                raise ValueError(f'{name} parameter lacks required fields')
        names = [p['name'] for p in inputs + params]
        if len(names) != len(set(names)) or not all(isinstance(n, str) and re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', n) for n in names):
            raise ValueError(f'{name} arguments {names!r} must be unique identifiers')
        ports = [p['portId'] for p in card['returns']['output_ports']]
        if not ports or 'out_1' not in ports or len(ports) != len(set(ports)) or not all(re.fullmatch(r'out_[1-9][0-9]*', p) for p in ports):
            raise ValueError(f'{name} output ports {ports!r} must include out_1 and use out_1, out_2, ... consistently in code and bindings')
        tree = ast.parse(code)
        compile(tree, '<operator>', 'exec')
        functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'execute']
        if len(functions) != 1:
            raise ValueError(f'{name} needs one top-level execute function')
        args = functions[0].args
        if args.vararg or args.posonlyargs:
            raise ValueError(f'{name} needs explicit named arguments')
        actual = [a.arg for a in args.args + args.kwonlyargs]
        if set(actual) != set(names):
            raise ValueError(f'{name} card arguments do not match execute signature')
        required = set(a.arg for a in args.args[:len(args.args)-len(args.defaults)])
        required.update(a.arg for a, d in zip(args.kwonlyargs, args.kw_defaults) if d is None)
        declared_required = {p['name'] for p in inputs if p.get('required', True)} | {p['name'] for p in params if not p.get('optional', False)}
        if required != declared_required:
            raise ValueError(f'{name} required arguments do not match card')
        defaults = {a.arg: d for a, d in zip(args.args[len(args.args)-len(args.defaults):], args.defaults)}
        defaults.update({a.arg: d for a, d in zip(args.kwonlyargs, args.kw_defaults) if d is not None})
        for param in params:
            if param.get('optional'):
                if 'default' not in param:
                    raise ValueError(f'{name} optional parameter lacks a default')
                try:
                    default = ast.literal_eval(defaults[param['name']])
                except (ValueError, TypeError, KeyError):
                    raise ValueError(f'{name} default must be a literal matching its card') from None
                if default != param['default']:
                    raise ValueError(f'{name} parameter default differs from card')
        for returned in _literal_return_ports(functions[0]):
            if returned != set(ports):
                raise ValueError(f'{name} code returns ports {sorted(returned)}, but card declares {ports!r}; use identical out_1, out_2 keys')
        ops[name] = {'card': card, 'code': code, 'ports': set(ports)}
    if not ops:
        raise ValueError('No operators returned')
    steps = {}
    table_ids = set(question['tables'])
    for step in value['steps']:
        sid, name = step['id'], step['operator']
        if not _identifier(sid) or sid in steps or name not in ops:
            raise ValueError(f'Invalid step or operator: {sid}')
        card = ops[name]['card']
        expected_inputs = {p['name'] for p in card['input_ports']}
        required_inputs = {p['name'] for p in card['input_ports'] if p.get('required', True)}
        bound = step['inputs']
        if not required_inputs <= bound.keys() or not bound.keys() <= expected_inputs:
            raise ValueError(f'{sid} inputs {sorted(bound)} do not match card; required={sorted(required_inputs)}, allowed={sorted(expected_inputs)}')
        for ref in bound.values():
            if set(ref) == {'table'} and ref['table'] in table_ids:
                continue
            if set(ref) == {'step', 'port'} and ref['step'] in steps and ref['port'] in steps[ref['step']]:
                continue
            raise ValueError(f'{sid} has an invalid input binding {ref!r}; table IDs are {sorted(table_ids)!r}, '
                             f'and step bindings must reference an earlier step and its declared port')
        params = {p['name'] for p in card['parameters']}
        required_params = {p['name'] for p in card['parameters'] if not p.get('optional', False)}
        if not required_params <= step['parameters'].keys() or not step['parameters'].keys() <= params:
            raise ValueError(f'{sid} parameters do not match card')
        def check_parameter_refs(value):
            if isinstance(value, dict):
                if set(value) == {'step', 'port'}:
                    if value['step'] not in steps or value['port'] not in steps[value['step']]:
                        raise ValueError(f"{sid} parameter references invalid port {value!r}; available={steps!r}")
                else:
                    for nested in value.values():
                        check_parameter_refs(nested)
            elif isinstance(value, list):
                for nested in value:
                    check_parameter_refs(nested)
        check_parameter_refs(step['parameters'])
        steps[sid] = ops[name]['ports']
    if not steps:
        raise ValueError('No steps returned')
    check_answer_bindings(value, question, steps)
    for item in value['operators']:
        check_parameter_contract(item['card'], item['code'], value['steps'])
    check_composition_bindings(value, ops)
    return ops


def abstract_questions(group_path, question_ids=None, output_dir=None, call_model=None, parallel=2, overwrite=False,
                       replace_failed=False):
    """Save candidates and source bindings; execution and semantic validation are separate."""
    group_path = Path(group_path).resolve()
    store = group_path.parent.parent
    group_id = group_path.stem
    output = Path(output_dir).resolve() if output_dir else store / 'abstractions'
    group = json.loads(group_path.read_text(encoding='utf-8-sig'))
    if parallel < 1:
        raise ValueError('parallel must be positive')
    if question_ids is not None:
        missing = set(question_ids) - {q['id'] for q in group['questions']}
        if missing:
            raise ValueError(f'Unknown question IDs: {sorted(missing)}')
    selected = [q for q in group['questions'] if question_ids is None or q['id'] in question_ids]
    if call_model is None:
        from flowagent.utils.llm_caller import ModelClient
        call_model = ModelClient().call

    def work(question):
        qid = question['id']
        if not _identifier(qid):
            raise ValueError('Question ID must use lowercase snake_case')
        if not question.get('code'):
            return {'status': 'skipped', 'reason': 'Source code is missing'}
        folder = output / group_id / qid
        bundle_file = folder / 'bundle.json'
        if bundle_file.is_file() and not overwrite:
            bundle_path = bundle_file.relative_to(store).as_posix() if folder.is_relative_to(store) else str(bundle_file)
            return {'status': 'candidate', 'bundle': bundle_path}
        if folder.exists() and not bundle_file.is_file():
            raise FileExistsError(f'Incomplete candidate directory exists: {folder}')
        source_path = (store / question['code']).resolve()
        if not source_path.is_relative_to(store):
            raise ValueError('Source code path must be inside the data store')
        if not source_path.is_file():
            return {'status': 'skipped', 'reason': 'Source code file is missing'}
        source = source_path.read_text(encoding='utf-8')
        prompt = _prompt(group, question, source)
        previous_validation = question.get('validation', {})
        previous_bundle = question.get('abstraction', {}).get('bundle')
        if overwrite and previous_bundle and previous_validation.get('status') not in (None, 'passed'):
            previous_path = (store / previous_bundle).resolve()
            if previous_path.is_file():
                prior = json.loads(previous_path.read_text(encoding='utf-8'))
                prior_code = {op['name']: (previous_path.parent / op['code']).read_text(encoding='utf-8')
                              for op in prior['operators']}
                feedback = {'status': previous_validation['status'],
                            'error': str(previous_validation.get('error') or '')[-3000:],
                            'differences': previous_validation.get('differences', []),
                            'steps': prior['steps'], 'operators': prior_code}
                prompt += '\nPREVIOUS REPLAY FAILURE (correct it while preserving source semantics):\n' + json.dumps(feedback, ensure_ascii=False)
        calls = 1
        try:
            raw = call_model(prompt)
        except Exception as exc:
            return {'status': 'failed', 'reason': f'{type(exc).__name__}: {exc}',
                    'model_calls': calls, 'repairs': 0}
        for attempt in range(2):
            try:
                result = _parse_response(raw)
                for item in result['operators']:
                    for parameter in item['card']['parameters']:
                        parameter.setdefault('allowed_values', None)
                for step in result['steps']:
                    for port, binding in step['inputs'].items():
                        if isinstance(binding, str) and binding in question['tables']:
                            step['inputs'][port] = {'table': binding}
                _normalize_literal_inputs(result, set(question['tables']))
                ops = validate_candidate(result, question)
                warnings = check_composition_bindings(result, ops)
                for item in result['operators']:
                    warnings.extend(check_operator_interface(item['card'], item['code']))
                contract_check = {'status': 'passed', 'checks': {'interface': 'passed', 'parameters': 'passed',
                                  'bindings': 'passed', 'behavior': 'unverified'}, 'warnings': warnings}
                break
            except (ValueError, KeyError, TypeError, SyntaxError, IndexError) as exc:
                if attempt:
                    return {'status': 'failed', 'reason': f'{type(exc).__name__}: {exc}',
                            'contract_error': getattr(exc, 'detail', {'message': str(exc)}),
                            'model_calls': calls, 'repairs': 1}
                calls += 1
                try:
                    raw = call_model(prompt + '\nPREVIOUS_RESPONSE:\n' + raw + '\nREPAIR ERROR: '
                                     + f'{type(exc).__name__}: {exc}'
                                     + '\nCorrect the JSON or binding error. Return a complete JSON object only; do not invent source semantics.')
                except Exception as repair_exc:
                    return {'status': 'failed', 'reason': f'{type(repair_exc).__name__}: {repair_exc}',
                            'model_calls': calls, 'repairs': 1}
        folder.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=f'.{qid}_', dir=folder.parent) as temporary:
            if not Path(temporary).resolve().is_relative_to(folder.parent.resolve()):
                raise ValueError('Temporary candidate directory is outside its output directory')
            staging = Path(temporary) / 'candidate'
            entries = []
            for name, item in ops.items():
                card = {**item['card'], 'source': {'group_id': group_id, 'question_id': qid},
                        'stage': 'operator_abstracted'}
                _write_json(staging / 'cards' / f'{name}.json', card)
                code_path = staging / 'operators' / f'{name}.py'
                code_path.parent.mkdir(parents=True, exist_ok=True)
                code_path.write_text(item['code'].rstrip() + '\n', encoding='utf-8')
                entries.append({'name': name, 'card': f'cards/{name}.json', 'code': f'operators/{name}.py'})
            bundle = {'version': '1.0', 'source': {'group_id': group_id, 'question_id': qid,
                      'group_file': f'groups/{group_path.name}'}, 'status': 'candidate',
                      'operators': entries, 'steps': result['steps'], 'output_mode': result.get('output_mode', 'fields'),
                      'outputs': result['outputs'], 'contract_check': contract_check,
                      'requirements_coverage': {'source': 'model_self_report', 'status': 'unverified',
                                                'items': result.get('requirements_coverage', [])}}
            _write_json(staging / 'bundle.json', bundle)
            previous = Path(temporary) / 'previous'
            if folder.exists():
                _rename_with_retry(folder, previous)
            try:
                _rename_with_retry(staging, folder)
            except OSError:
                if previous.exists():
                    _rename_with_retry(previous, folder)
                raise
        return {'status': 'candidate', 'bundle': (folder / 'bundle.json').relative_to(store).as_posix() if folder.is_relative_to(store) else str(folder / 'bundle.json'),
                'model_calls': calls, 'repairs': calls - 1, 'operator_count': len(ops), 'step_count': len(result['steps'])}

    outcomes = {}
    with ThreadPoolExecutor(max_workers=parallel) as pool:
        futures = {pool.submit(work, q): q for q in selected}
        for future in as_completed(futures):
            q = futures[future]
            try:
                outcome = future.result()
            except Exception as exc:
                outcome = {'status': 'failed', 'reason': f'{type(exc).__name__}: {exc}'}
            if overwrite and not replace_failed and outcome['status'] == 'failed' and q.get('abstraction', {}).get('status') == 'candidate':
                q['abstraction_attempt'] = outcome
            else:
                q['abstraction'] = outcome
                q.pop('abstraction_attempt', None)
                if (outcome['status'] == 'candidate' and outcome.get('model_calls')) or (replace_failed and outcome['status'] != 'candidate'):
                    q.pop('validation', None)
                    q.pop('semantic_review', None)
            _write_json(group_path, group)
            outcomes[q['id']] = outcome
    results = [{'id': q['id'], **outcomes[q['id']]} for q in selected]
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', type=Path, required=True, help='Input group JSON')
    parser.add_argument('--questions', nargs='+', help='Question IDs; default: all')
    parser.add_argument('--output', type=Path, help='Candidate root; default: data/abstractions')
    parser.add_argument('--parallel', type=int, default=2)
    parser.add_argument('--overwrite', action='store_true', help='Replace an existing candidate after successful regeneration')
    parser.add_argument('--replace-failed', action='store_true', help='Mark failed regeneration as failed instead of using an older candidate')
    args = parser.parse_args()
    results = abstract_questions(args.group, args.questions, args.output, parallel=args.parallel, overwrite=args.overwrite,
                                 replace_failed=args.replace_failed)
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 1 if any(r['status'] == 'failed' for r in results) else 0


if __name__ == '__main__':
    raise SystemExit(main())
