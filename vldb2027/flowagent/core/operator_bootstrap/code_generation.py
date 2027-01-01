"""Generate one readable Python analysis function per table-grounded question.

Execution results are candidate answers, not independently verified labels.
"""
import argparse
import ast
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import pandas as pd

from flowagent.core.table_summary import get_table_summary
from .question_generation import parse_json, read_table, table_path


def summarize_table(table):
    """Use the same compact column summary as online planning."""
    table_frame = read_table(table_path(table['path']))
    return {'id': table['id'], **get_table_summary(table_frame, table.get('name') or table['id'])}


def check_code(code):
    """Check Python syntax and the minimal solve(tables) calling convention."""
    tree = ast.parse(code)
    compile(tree, '<generated>', 'exec')
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name == 'solve']
    if len(functions) != 1:
        raise ValueError('Expected one top-level solve(tables) function')
    args = functions[0].args
    if (len(args.posonlyargs) + len(args.args) != 1 or args.vararg or args.kwarg
            or args.kwonlyargs or args.defaults):
        raise ValueError('Expected solve(tables) with one required positional argument')
    if (args.posonlyargs + args.args)[0].arg != 'tables':
        raise ValueError('The solve argument must be named tables')


def _prompt(group, batch):
    table_ids = {table_id for _, question in batch for table_id in question['tables']}
    summaries = [summarize_table(table) for table in group['tables'] if table['id'] in table_ids]
    relation_ids = {rid for _, question in batch for rid in question.get('relationship_ids', [])}
    relationships = [r for r in group.get('relationships', []) if r['id'] in relation_ids]
    public_keys = ('id', 'question', 'tables', 'columns', 'constraints', 'answer_schema', 'relationship_ids')
    requests = [{'item': index, **{key: question[key] for key in public_keys if key in question}}
                for index, question in batch]
    return (
        'Generate one Python source file for each question. Return only JSON: '
        '{"items":[{"item": integer, "code": "complete Python source", '
        '"requirements_coverage":[{"requirement":"requested outcome", '
        '"implementation":"how code produces it"}]}]}. '
        'Preserve each item number. Each file must define solve(tables), where tables maps '
        'table IDs to pandas DataFrames. Return JSON-serializable values with the requested '
        'answer_schema keys when compatible; the question and constraints take precedence over an incomplete '
        'answer_schema. Cover every requested result, group, metric and chart, including dynamic groups '
        'present in the data; never silently limit outputs to examples in the schema. '
        'Use descriptive metric and grouping names, represent grouped answers as a list of records when '
        'consistent with answer_schema, identify units such as ratios or percentages, and retain adequate '
        'numeric precision. Return calculated values rather than explanatory prose. '
        'List each requirement and its actual implementation in requirements_coverage; this is a model '
        'self-report, not independent verification. Convert NumPy scalars as needed. Use the stated table relationships. '
        'Use common Python analysis, statistics, machine learning or plotting packages as needed. '
        'Make the analytical steps clear. Handle missing values, numeric/date formats, and other '
        'data issues when needed and follow the question constraints. Avoid redundant validation, '
        'unnecessary wrappers, and excessive try-except. Do not hard-code answers, embed table rows, '
        'read input files, or execute code at import time. Do not invent unspecified parameters; '
        'where necessary use a clear conventional choice and document it in the code. For rates, '
        'explicitly compute numerator and denominator, document missing-value treatment and divide. '
        'Make answer keys and dynamic key construction explicit and stable so another program can reproduce them. '
        'For plots save the actual image and return numeric answers separately; do not claim the image was evaluated.\n'
        'Table summaries: ' + json.dumps(summaries, ensure_ascii=False, default=str) + '\n'
        'Relationships: ' + json.dumps(relationships, ensure_ascii=False) + '\n'
        'Questions: ' + json.dumps(requests, ensure_ascii=False)
    )


def generate_codes(data, call_model, output_dir, *, source_file=None, batch_size=3, parallel=2):
    """Generate files and a manifest; call_model(prompt) returns a JSON string.

    ``data`` is a group object or a list of group objects. Tables are referenced
    by path, and each manifest record refers to its group and table IDs.
    The model callable must be thread-safe when parallel is greater than one.
    """
    if batch_size < 1 or parallel < 1:
        raise ValueError('batch_size and parallel must be positive')
    groups = data if isinstance(data, list) else [data]
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    records, batches = [], []
    for group_index, group in enumerate(groups, 1):
        batch = []
        for index, question in enumerate(group['questions'], 1):
            record = {'group': group_index, 'question_id': question['id'],
                      'question': question['question'], 'tables': question['tables'],
                      'code': None, 'status': 'pending'}
            records.append(record)
            batch.append((index, question, record))
            if len(batch) == batch_size:
                batches.append((group_index, group, batch))
                batch = []
        if batch:
            batches.append((group_index, group, batch))

    def generate(batch_info):
        group_index, group, batch = batch_info
        prompt_batch = [(index, question) for index, question, _ in batch]
        result = parse_json(call_model(_prompt(group, prompt_batch)))
        rows = result['items']
        by_item = {}
        for row in rows:
            item = row['item']
            if item in by_item:
                raise ValueError(f'Duplicate model response item: {item}')
            by_item[item] = row
        for index, _, record in batch:
            row = by_item.get(index)
            if row is None:
                record.update(status='failed', error='Model did not return this item')
                continue
            try:
                code = row['code']
                check_code(code)
                relative = Path(f'group_{group_index}') / f'question_{index}.py'
                destination = output_dir / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_text(code.rstrip() + '\n', encoding='utf-8')
                record.update(code=relative.as_posix(), status='generated',
                              requirements_coverage=row.get('requirements_coverage', []))
            except (KeyError, TypeError, ValueError, SyntaxError, OSError) as exc:
                record.update(status='failed', error=f'{type(exc).__name__}: {exc}')

    with ThreadPoolExecutor(max_workers=parallel) as executor:
        futures = {executor.submit(generate, batch): batch for batch in batches}
        for future in as_completed(futures):
            try:
                future.result()
            except Exception as exc:
                for _, _, record in futures[future][2]:
                    if record['status'] == 'pending':
                        record.update(status='failed', error=f'{type(exc).__name__}: {exc}')
    manifest = {'version': '1.0', 'input': str(Path(source_file).resolve()) if source_file else None,
                'results': records}
    (output_dir / 'manifest.json').write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    return manifest


_RUNNER = r'''
import importlib.util, json, sys
import pandas as pd
with open(sys.argv[2], encoding="utf-8") as handle:
    raw = json.load(handle)
tables = {t["id"]: (pd.read_excel(t["path"]) if t["path"].lower().endswith((".xls", ".xlsx"))
                     else pd.read_csv(t["path"])) for t in raw}
spec = importlib.util.spec_from_file_location("generated_analysis", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
answer = module.solve(tables)
with open(sys.argv[3], "w", encoding="utf-8") as handle:
    json.dump(answer, handle, ensure_ascii=False, allow_nan=False)
'''


def execute_code(code_path, tables, artifact_dir, timeout=60):
    """Run generated code in a subprocess; this is not a security sandbox."""
    code_path = Path(code_path).resolve()
    artifact_dir = Path(artifact_dir).resolve()
    with tempfile.TemporaryDirectory(prefix='bootstrap_') as temp:
        work = Path(temp)
        # Keep protocol files outside the child working directory so outputs can be collected.
        workdir = work / 'work'
        workdir.mkdir()
        inputs, output = work / 'tables.json', work / 'answer.json'
        resolved_tables = [{**table, 'path': str(table_path(table['path']).resolve())} for table in tables]
        inputs.write_text(json.dumps(resolved_tables, ensure_ascii=False, allow_nan=False), encoding='utf-8')
        env = os.environ.copy()
        env['MPLBACKEND'] = 'Agg'
        env['PYTHONIOENCODING'] = 'utf-8'
        try:
            completed = subprocess.run([sys.executable, '-c', _RUNNER, str(code_path),
                                        str(inputs), str(output)], cwd=workdir, env=env,
                                       capture_output=True, text=True, encoding='utf-8',
                                       errors='replace', timeout=timeout)
        except subprocess.TimeoutExpired:
            return {'status': 'timeout', 'answer': None, 'error': f'Exceeded {timeout} seconds', 'artifacts': []}
        if completed.returncode:
            return {'status': 'execution_failed', 'answer': None,
                    'error': (completed.stderr or completed.stdout)[-4000:], 'artifacts': []}
        answer = json.loads(output.read_text(encoding='utf-8'))
        artifacts = []
        for path in workdir.rglob('*'):
            if path.is_file():
                relative = path.relative_to(workdir)
                dest = artifact_dir / relative
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, dest)
                artifacts.append(relative.as_posix())
        return {'status': 'success', 'answer': answer, 'error': None, 'artifacts': artifacts}


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def build_group(data, group_id, call_model, store_dir, *, batch_size=3, parallel=2,
                timeout=60, overwrite=False):
    """Persist one group and generate/execute its missing questions."""
    if not re.fullmatch(r'[A-Za-z0-9_-]+', group_id):
        raise ValueError('group_id may contain only letters, digits, _ and -')
    store = Path(store_dir).resolve()
    group_path = store / 'groups' / f'{group_id}.json'
    index_path = store / 'index.json'
    if group_path.exists():
        group = json.loads(group_path.read_text(encoding='utf-8'))
        # Prevent accidentally mixing a reused ID with a different dataset or questions.
        clean = lambda q: {k: v for k, v in q.items() if k not in
                           {'code', 'execution', 'requirements_coverage', 'abstraction', 'validation', 'semantic_review'}}
        existing = [clean(q) for q in group['questions']]
        incoming = [clean(q) for q in data['questions']]
        if group['tables'] != data['tables'] or existing != incoming or group.get('relationships', []) != data.get('relationships', []):
            raise ValueError('group_id already identifies a different input; use a new group_id')
    else:
        group = json.loads(json.dumps(data, ensure_ascii=False))
    ids = [q['id'] for q in group['questions']]
    if len(ids) != len(set(ids)):
        raise ValueError('Question IDs must be unique within a group')
    index = json.loads(index_path.read_text(encoding='utf-8')) if index_path.exists() else {'version': '1.0', 'groups': {}}
    index['groups'][group_id] = {'path': f'groups/{group_id}.json'}
    _write_json(group_path, group)
    _write_json(index_path, index)
    pending = [q for q in group['questions'] if overwrite or q.get('execution', {}).get('status') != 'success']
    if not pending:
        group['state'] = 'code_completed' if group['questions'] else 'questions_generated'
        _write_json(group_path, group)
        return group
    group['state'] = 'code_in_progress'
    _write_json(group_path, group)
    # Temporary generation avoids overwriting previously accepted code on failed regeneration.
    with tempfile.TemporaryDirectory(prefix='bootstrap_gen_') as temp:
        temp_path = Path(temp)
        generated = generate_codes({**group, 'questions': pending}, call_model, temp_path,
                                   batch_size=batch_size, parallel=parallel)
        for question, record in zip(pending, generated['results']):
            for stale in ('abstraction', 'validation', 'semantic_review', 'requirements_coverage'):
                question.pop(stale, None)
            if record['status'] != 'generated':
                question['execution'] = {'status': 'generation_failed', 'answer': None,
                                         'error': record.get('error'), 'artifacts': []}
            else:
                question['requirements_coverage'] = {'source': 'model_self_report', 'status': 'unverified',
                                                     'items': record.get('requirements_coverage', [])}
                ordinal = ids.index(question['id']) + 1
                relative = Path('code') / group_id / f'question_{ordinal}.py'
                dest = store / relative
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(temp_path / record['code'], dest)
                question['code'] = relative.as_posix()
                artifact_path = store / 'code' / group_id / f'question_{ordinal}_artifacts'
                selected = [t for t in group['tables'] if t['id'] in question['tables']]
                try:
                    execution = execute_code(dest, selected, artifact_path, timeout)
                    execution['artifacts'] = [(artifact_path / p).relative_to(store).as_posix()
                                              for p in execution['artifacts']]
                    question['execution'] = execution
                except (OSError, ValueError, json.JSONDecodeError) as exc:
                    question['execution'] = {'status': 'execution_failed', 'answer': None,
                                             'error': f'{type(exc).__name__}: {exc}', 'artifacts': []}
            _write_json(group_path, group)
    group['state'] = ('code_completed' if all(q.get('execution', {}).get('status') == 'success'
                                             for q in group['questions']) else 'code_partial')
    _write_json(group_path, group)
    return group


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True, help='Question generation JSON')
    parser.add_argument('--output', type=Path, default=Path(__file__).parent / 'data',
                        help='Persistent data directory (default: operator_bootstrap/data)')
    parser.add_argument('--batch-size', type=int, default=3)
    parser.add_argument('--parallel', type=int, default=2)
    parser.add_argument('--group-id', required=True, help='Stable ID for this table group')
    parser.add_argument('--timeout', type=float, default=60)
    parser.add_argument('--overwrite', action='store_true', help='Regenerate successful questions too')
    args = parser.parse_args()
    data = json.loads(args.input.read_text(encoding='utf-8-sig'))
    from flowagent.utils.llm_caller import ModelClient
    client = ModelClient()
    groups = data if isinstance(data, list) else [data]
    results = [build_group(group, args.group_id if len(groups) == 1 else f'{args.group_id}_{i}',
                           client.call, args.output, batch_size=args.batch_size,
                           parallel=args.parallel, timeout=args.timeout, overwrite=args.overwrite)
               for i, group in enumerate(groups, 1)]
    questions = [q for group in results for q in group['questions']]
    passed = sum(q.get('execution', {}).get('status') == 'success' for q in questions)
    print(json.dumps({'executed': passed, 'total': len(questions), 'index': str(args.output / 'index.json')}))
    return 0 if passed == len(questions) else 1


if __name__ == '__main__':
    raise SystemExit(main())
