"""Rescore saved table-craft executions without rerunning DSL; incomplete evidence is skipped."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

from experiments.benchmarks.load_datasets import create_benchmark
from experiments.runners.schemas import ResultSpec
from flowagent.core.answer.focused_table_answer import answer_from_focused_table


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_digest(path: Path, expected: str) -> str:
    """Allow Git's Windows checkout conversion only when original LF bytes match."""
    raw = path.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if actual == expected:
        return actual
    if path.suffix in {'.json', '.jsonl'}:
        lf_digest = hashlib.sha256(raw.replace(b'\r\n', b'\n')).hexdigest()
        if lf_digest == expected:
            return lf_digest
    raise ValueError(f'Mismatched original evidence: {path.name}')


def verify_original(run: Path, evidence: Path) -> None:
    manifest = json.loads(evidence.read_text(encoding='utf8'))
    entry = next((r for r in manifest['runs'] if r['run_id'] == run.name), None)
    if entry is None:
        raise ValueError('Run not found in frozen evidence manifest')
    for name, expected in entry['raw_hashes'].items():
        path = run / name
        if not path.is_file():
            raise ValueError(f'Missing or mismatched original evidence: {name}')
        source_digest(path, expected)


def complete_terminal_tables(plan: dict, execution: dict) -> dict:
    """Recover only complete logged previews which reproduce the original output hash."""
    if not execution.get('execution_success'):
        raise ValueError('No successful executed operator results')
    steps = plan.get('steps', [])
    if not steps:
        raise ValueError('No saved operator plan')
    used = {s.get('input') for s in steps}
    terminal = [s['id'] for s in steps if s['id'] not in used]
    if not terminal:
        raise ValueError('No terminal steps')
    output = {o['step']: o for o in execution.get('outputs', [])}
    tables = {}
    for step in terminal:
        entry = output.get(step)
        if not entry or not isinstance(entry.get('preview'), list) or len(entry['preview']) != entry.get('rows'):
            raise ValueError(f'Complete terminal table not saved: {step}')
        cols = entry.get('columns')
        if not isinstance(cols, list) or len(set(cols)) != len(cols):
            raise ValueError(f'Invalid terminal columns: {step}')
        frame = pd.DataFrame(entry['preview'], columns=cols)
        actual = hashlib.sha256(frame.to_json(orient='split', index=False).encode()).hexdigest()
        if actual != entry.get('output_sha256'):
            raise ValueError(f'Terminal preview hash mismatch: {step}')
        tables[step] = frame
    return tables


def saved_attempts(folder: Path):
    """Read saved plan and execution pairs in reverse attempt order; never run them."""
    for path in sorted(folder.glob('execute_*.json'), reverse=True):
        suffix = path.stem.removeprefix('execute_')
        if not suffix.isdigit():
            continue
        plan = folder / f'plan_{suffix}.json'
        if plan.is_file():
            yield suffix, json.loads(plan.read_text(encoding='utf8')), json.loads(path.read_text(encoding='utf8')), {
                'plan_sha256': digest(plan), 'execution_sha256': digest(path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--parallel', type=int, choices=range(1, 11), default=5)
    parser.add_argument('--resume-from', type=Path, help='Reuse valid answers from a prior audit and retry only failed answer calls')
    parser.add_argument('--evidence', type=Path, default=Path('overleaf/FlowAgent_ICDE2027/evidence/infiagent68_evaluation_20261103.json'))
    args = parser.parse_args()
    run = args.run_dir.resolve()
    verify_original(run, args.evidence)
    if args.output_dir.exists():
        raise FileExistsError('Refuse to overwrite an existing reassessment')
    original = [json.loads(line) for line in (run / 'predictions.jsonl').read_text(encoding='utf8').splitlines() if line.strip()]
    ids = [r['task_id'] for r in original]
    if len(ids) != 257 or len(set(ids)) != 257:
        raise ValueError('Expected the 257 unique original task predictions')
    benchmark = create_benchmark('infiagent', {})
    tasks = {t.task_id: t for t in benchmark.load_tasks('dev')}
    if set(ids) - set(tasks):
        raise ValueError('Original tasks missing from local public dataset')
    # Preflight every task before model calls; preview-only, failed and absent tables remain unavailable.
    prepared, audit = {}, {}
    for task_id in ids:
        folder = run / 'details' / f'{task_id}.craft'
        errors = []
        for attempt, plan, execution, source_hashes in saved_attempts(folder):
            try:
                prepared[task_id] = (attempt, complete_terminal_tables(plan, execution), source_hashes)
                break
            except (KeyError, TypeError, ValueError) as exc:
                errors.append(str(exc))
        if task_id not in prepared:
            audit[task_id] = {'status': 'unavailable', 'reasons': errors or ['No saved plan and execution pair']}
    from flowagent.utils.llm_caller import ModelClient
    llm = ModelClient() if prepared else None
    args.output_dir.mkdir(parents=True)
    checkpoint_dir = args.output_dir / 'answer_checkpoints'
    checkpoint_dir.mkdir()
    def answer_one(task_id):
        task = tasks[task_id]
        attempt, tables, source_hashes = prepared[task_id]
        try:
            answer, trace = answer_from_focused_table(llm, task.instruction, tables,
                output_description=task.output_contract.description, output_format=task.output.format,
                output_names=task.output.names)
            record = {'status': 'answered', 'source_attempt': attempt, 'source_hashes': source_hashes, 'answer_trace': trace}
            result = ResultSpec(benchmark='infiagent', task_id=task_id, method='table_craft_focused_rescore', status='success', answer=answer)
        except Exception as exc:
            record = {'status': 'answer_failed', 'source_attempt': attempt, 'source_hashes': source_hashes, 'error': f'{type(exc).__name__}: {exc}'}
            result = ResultSpec(benchmark='infiagent', task_id=task_id, method='table_craft_focused_rescore', status='error', error=str(exc))
        checkpoint = checkpoint_dir / f'{task_id}.json'
        checkpoint.write_text(json.dumps({'audit': record, 'prediction': result.to_dict()}, ensure_ascii=False, indent=2), encoding='utf8')
        return task_id, record, result
    by_id = {}
    if args.resume_from:
        previous = json.loads((args.resume_from / 'audit.json').read_text(encoding='utf8'))
        if Path(previous['source_run']).resolve() != run:
            raise ValueError('Previous answers refer to a different source run')
        for task_id, record in previous['cases'].items():
            if record.get('status') != 'answered':
                continue
            if task_id not in prepared or record.get('source_hashes') != prepared[task_id][2]:
                raise ValueError(f'Previous answer evidence changed: {task_id}')
            audit[task_id] = {**record, 'reused_from': str(args.resume_from)}
            by_id[task_id] = ResultSpec(benchmark='infiagent', task_id=task_id,
                method='table_craft_focused_rescore', status='success', answer=record['answer_trace']['answer'])
    with ThreadPoolExecutor(max_workers=args.parallel) as pool:
        futures = [pool.submit(answer_one, task_id) for task_id in ids if task_id in prepared and task_id not in by_id]
        for index, future in enumerate(as_completed(futures), 1):
            task_id, record, result = future.result()
            audit[task_id] = record
            by_id[task_id] = result
            if index % 20 == 0 or index == len(futures):
                print(f'answer progress: {index}/{len(futures)}', flush=True)
    results = [by_id.get(task_id) or ResultSpec(benchmark='infiagent', task_id=task_id,
        method='table_craft_focused_rescore', status='skipped', error='Saved complete terminal result unavailable') for task_id in ids]
    predictions = args.output_dir / 'predictions.jsonl'
    predictions.write_text(''.join(json.dumps(r.to_dict(), ensure_ascii=False) + '\n' for r in results), encoding='utf8')
    frozen_hash = digest(predictions)
    # Gold is loaded only after all new predictions have been frozen.
    specs = [e for e in benchmark.load_eval_specs('dev') if e.task_id in set(ids)]
    if {e.task_id for e in specs} != set(ids):
        raise ValueError('Private evaluation set does not match the original tasks')
    metrics = benchmark.evaluate(results, specs)
    old_audit = json.loads((run / 'evaluation_audit.json').read_text(encoding='utf8'))
    old_scores = {s['task_id']: s for s in old_audit['answer_scores']}
    new_scores = {s['task_id']: s for s in metrics.get('task_metrics', [])}
    answered_ids = [k for k, v in audit.items() if v['status'] == 'answered']
    paired = {'tasks': len(answered_ids),
              'old_equivalent_correct': sum(bool(old_scores[k]['task_normalized_correct']) for k in answered_ids),
              'new_equivalent_correct': sum(bool(new_scores[k]['task_normalized_correct']) for k in answered_ids)}
    counts = {status: sum(a['status'] == status for a in audit.values()) for status in ('answered', 'answer_failed', 'unavailable')}
    (args.output_dir / 'audit.json').write_text(json.dumps({'source_run': str(run), 'source_prediction_sha256': digest(run / 'predictions.jsonl'),
        'new_prediction_sha256': frozen_hash, 'counts': counts, 'paired_answered_only': paired, 'cases': audit,
        'previous_answer_run': str(args.resume_from) if args.resume_from else None,
        'provenance_note': 'Individual plan and execution logs are not authenticated by the five root file hashes; verify the original archive separately.',
        'usage': llm.usage_snapshot() if llm else {}}, ensure_ascii=False, indent=2), encoding='utf8')
    (args.output_dir / 'metrics.json').write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding='utf8')
    print(json.dumps({'counts': counts, 'predictions_sha256': frozen_hash, 'metrics': metrics.get('counts')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
