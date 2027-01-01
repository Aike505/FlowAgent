"""
审查已保存的 FlowDSL，不调用模型或运行算子。
关键要素：文法解析、算子接口检查与流程数据依赖检查。
"""

import argparse
import json
from pathlib import Path

from lark.exceptions import LarkError

from flowagent.core.dsl.generation import _cards
from flowagent.core.execution.ast_builder import LiteralString
from flowagent.core.execution.validator import DSLValidator


def _check_interfaces(ast, validator):
    bodies = ast['flows'].values()
    for body in bodies:
        for op in body.get('ops', []):
            name, args = op['name'], op.get('args', {})
            if name == 'load_table':
                raise ValueError('Tables must be preloaded and passed via contract inputs')
            if name not in validator.all_ops_map:
                raise ValueError(f'Unknown operator: {name}')
            card = validator.all_ops_map[name]
            required = {p['name'] for p in card.get('input_ports', []) if p.get('required', True)}
            if required - args.keys():
                raise ValueError(f'Operator {name} missing required inputs: {sorted(required - args.keys())}')
            validator._validate_and_fix_single_operator(name, args, auto_fix=False)


def _check_dependencies(ast, validator, input_contract):
    validator.validate_ast(ast, auto_fix=False, preflight=False)
    for flow_name, body in ast.get('flows', {}).items():
        produced = {}
        parameters = set(body.get('params', []))
        for op in body.get('ops', []):
            name = op['name']
            ports = validator.operators_spec[name]['input_ports']
            for key, value in op.get('args', {}).items():
                if key not in ports:
                    continue
                if isinstance(value, LiteralString):
                    raise ValueError(f'Flow {flow_name}: input {key} must reference a flow parameter or step output')
                for ref in validator._iter_reference_candidates(value):
                    if '.' in ref:
                        root, port = ref.split('.', 1)
                        if root in produced and port not in produced[root]:
                            raise ValueError(f"Flow {flow_name}: unknown output port {ref}")
                    elif ref not in parameters:
                        raise ValueError(f'Flow {flow_name}: unknown input reference {ref}')
            card = validator.all_ops_map[name]
            produced[op.get('result_var')] = {p['portId'] for p in card.get('returns', {}).get('output_ports', [])}
        for ref in body.get('returns', {}).values():
            root, port = ref.split('.', 1)
            if root in produced and port not in produced[root]:
                raise ValueError(f"Flow {flow_name}: unknown output port {ref}")
    if input_contract is not None:
        available = set(input_contract)
        for statement in ast.get('main', {}).get('statements', []):
            for ref in statement.get('args', {}).values():
                if isinstance(ref, str) and ref.startswith('contract.') and ref[9:] not in available:
                    raise ValueError(f'Unknown input contract: {ref}')


def _check_project_fields(ast, cards, input_columns):
    """Propagate only known Project schemas. Other operators are checked on real inputs."""
    from flowagent.library.operator_library.prepbench.field_contract import project_columns

    for statement in ast["main"]["statements"]:
        body = ast["flows"][statement["flow_name"]]
        known = {key: input_columns.get(ref[9:]) for key, ref in statement["args"].items()
                 if isinstance(ref, str) and ref.startswith("contract.")}
        for op in body.get("ops", []):
            if "prepbench_project" not in cards[op["name"]].get("tags", ()):
                continue
            args = op["args"]
            known[op["result_var"] + ".out_1"] = project_columns(args, known.get(args["df"]))


def validate_dsl(dsl_text, operator_cards, input_contract=None, case_id=None, dsl_file=None, *,
                 input_columns=None):
    """Return static check results; no execution, repair or semantic correctness claim."""
    report = {'case_id': case_id, 'status': 'failed', 'dsl_file': dsl_file,
              'checks': {'syntax': 'not_checked', 'operator_interface': 'not_checked',
                         'flow_dependencies': 'not_checked'}, 'message': ''}
    phase = 'syntax'
    try:
        validator = DSLValidator(operator_cards)
        ast = validator.parser.parse(dsl_text)
        report['checks'][phase] = 'pass'
        phase = 'operator_interface'
        _check_interfaces(ast, validator)
        report['checks'][phase] = 'pass'
        phase = 'flow_dependencies'
        _check_dependencies(ast, validator, input_contract)
        report['checks'][phase] = 'pass'
        if any("prepbench_project" in card.get("tags", ()) for card in validator.all_ops_map.values()):
            phase = 'project_fields'
            _check_project_fields(ast, validator.all_ops_map, input_columns or {})
            report['checks'][phase] = 'pass'
        report.update(status='pass', message='DSL 静态校验通过，可进入执行阶段。')
    except (LarkError, ValueError, KeyError, TypeError) as exc:
        report['checks'][phase] = 'failed'
        report['message'] = f'{type(exc).__name__}: {exc}'
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dsl', type=Path, required=True)
    parser.add_argument('--library-index', type=Path, required=True)
    parser.add_argument('--selection', type=Path, help='Selection JSON containing task-local operators')
    parser.add_argument('--output', type=Path, help='Validation JSON path; defaults to the DSL basename')
    args = parser.parse_args()
    selection = json.loads(args.selection.read_text(encoding='utf-8')) if args.selection else {}
    selections = [item['selection'] for item in selection.get('subtasks', [])]
    cards = _cards(args.library_index, selections)
    report = validate_dsl(args.dsl.read_text(encoding='utf-8'), cards,
                          case_id=selection.get('case_id', args.dsl.stem), dsl_file=args.dsl.name)
    output = args.output or args.dsl.with_suffix('.json')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report['status'] == 'pass' else 1


if __name__ == '__main__':
    raise SystemExit(main())
