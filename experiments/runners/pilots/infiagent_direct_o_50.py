"""Run frozen InfiAgent 50-task or full-dev Direct-O/Direct-O-Stat evaluation."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

import numpy as np
import pandas as pd
from dotenv import load_dotenv

from experiments.benchmarks.load_datasets import InfiAgentBenchmark, sha256_file
from experiments.benchmarks.load_evaluate import evaluate_infiagent
from experiments.runners.pilots import grammar_pilot as pilot
from experiments.runners.schemas import ResultSpec
from flowagent.core.answer.evidence_answer import extract_evidence_answer
from flowagent.core.operator_retrieval.operator_selector import OperatorSelector
from flowagent.core.task_planning.category_planner import CategoryPlanner
from flowagent.library.library_loader_local import _build_card, load_active_registry, load_library
from flowagent.utils.llm_caller import ModelClient
from flowagent.core.trace.run_record import record, digest


WORKSPACE = pilot.ROOT
DATA_ROOT = Path('experiments/benchmarks/data')
METHOD = 'Direct-O'
DAEVAL = pilot.REGISTRY.parent.parent / "daeval" / "registry.yaml"
GUIDANCE = """
Plan only the computations needed to answer all requested fields. Stop at the smallest complete
result tables. A separate reader formats answers, so never plan scalar extraction, text generation,
or rounding just for presentation. Keep group keys and every requested statistic. Independent
branches must consume the same relevant observations, not each other's summaries. Test raw samples,
not summary rows. Use the exact columns on the chosen input, preserving spaces and case.
Use sample standard deviation for pandas std unless the task specifies a different convention.
Compute both r and p with a paired hypothesis test if requested. A matrix alone has no p-value.
Keep user-specified statistical methods. For changes across rows establish the required order first.
"""


def evidence_origins(steps, generated):
    """Link actual published references to their inputs, not to plan order."""
    intents = {step["step_id"]: step["intent"] for step in steps}
    by_ref = {f"step_{item['step_id']}": item for item in generated["steps"]}

    def lineage(reference, visited):
        key = reference.split(".")[0]
        if key not in by_ref or key in visited:
            return []
        visited.add(key)
        item = by_ref[key]
        chain = []
        for value in item["inputs"].values():
            for ref in value if isinstance(value, list) else [value]:
                if isinstance(ref, str):
                    chain.extend(lineage(ref, visited))
        chain.append(dict(step=key, intent=intents[item["step_id"]], operator=item["operator"],
                          parameters=item["parameters"]))
        return chain

    return {name: lineage(ref, set()) for name, ref in generated["terminal_outputs"].items()}



def save(path, value):
    # Only a terminal task record is a resume checkpoint.
    temporary = path.with_suffix(path.suffix + '.tmp')
    pilot.write_json(temporary, value)
    temporary.replace(path)


def progress(phase, step, total, metrics=None):
    data = {'phase': phase, 'step': step, 'of': total, 'unit': 'tasks'}
    if metrics:
        data['m'] = metrics
    print('::orx:: ' + json.dumps(data), flush=True)


def make_selector(cards, model):
    # The constructor adds vectors to each entry. Its embedding cache is shared;
    # its candidate pools, model usage, and parameter evidence are task-local.
    selector = OperatorSelector({name: dict(item) for name, item in cards.items()}, model,
                                retrieval_mode='card_similarity')
    selector.card_grounded_only = True
    selector.allow_json_repair = False
    return selector


def save_retrieval(path, diagnostics, pools):
    rankings = {'global_ranking', 'category_ranking'}
    compact = {step: {key: value for key, value in detail.items() if key not in rankings}
               for step, detail in diagnostics['steps'].items()}
    save(path, {'steps': compact, 'candidates': pools})


def run_task(case, output, questions, cards, model_configs, statistics=False, persist_tables=False, daeval=False):
    case_id = case['id']
    task_id = f'infiagent-{case_id}'
    folder = output / 'cases' / str(case_id)
    folder.mkdir(parents=True, exist_ok=True)
    settings = dict(statistics=statistics, persist_tables=persist_tables, daeval=daeval)
    with record(folder / "manifest.json", task_id, "infiagent", settings) as run:
        run["registry_sha256"] = digest(DAEVAL if daeval else pilot.REGISTRY)
        row = _predict(case, questions, cards, model_configs, folder, **settings)
        run.update(status=row["status"], usage=row["usage"])
        return row


def _predict(case, questions, cards, model_configs, folder, statistics, persist_tables, daeval):
    case_id = case["id"]
    task_id = f"infiagent-{case_id}"
    started = time.perf_counter()
    model = None
    row = {**case, 'task_id': task_id, 'status': 'error', 'stage': 'input', 'answer': None,
           'dsl_generated': False, 'dsl_syntax_pass': False, 'dsl_static_pass': False,
           'execution_success': False, 'operators': [], 'executed_operators': [], 'timings': {}}
    try:
        model = ModelClient(*model_configs, max_retries=0)
        task, goal, schema, context = pilot.read_case(questions.parent, case_id)
        frame = pd.read_csv(questions.parent / 'da-dev-tables' / task['file_name'])
        row['stage'] = 'planning'
        stage_start = time.perf_counter()
        analysis_goal = GUIDANCE + goal if daeval else goal
        planner = CategoryPlanner(model)
        capabilities = planner.plan_capabilities(analysis_goal, schema, context,
                                                sorted({item['card']['category'] for item in cards.values()}), operator_catalog=cards,
                                                statistics=statistics)
        steps = planner.selection_steps(capabilities)
        row['timings']['planning'] = time.perf_counter() - stage_start
        row['planned_steps'] = len(steps)
        save(folder / 'planning.json', {'goal': goal, 'steps': steps, 'attempt': planner.last_attempt})
        if not steps or any(not step['capability'] for step in steps):
            raise ValueError('Planning returned no usable capability steps')

        row['stage'] = 'retrieval'
        stage_start = time.perf_counter()
        selector = make_selector(cards, model)
        queries = list(dict.fromkeys(step['capability'] for step in steps))
        vectors = model.embed(queries)
        if len(vectors) != len(queries):
            raise ValueError('Query embeddings missing or incomplete')
        selector._query_vectors = dict(zip(queries, np.asarray(vectors, dtype=float), strict=True))
        selector._query_embedding_attempted = set(queries)
        pools = {step['step_id']: list(selector._build_soft_candidate_pool(step['capability'], step['category_hints']))
                 for step in steps}
        row['timings']['retrieval'] = time.perf_counter() - stage_start
        diagnostics = pilot.retrieval_diagnostics(selector, pools, steps, 'capability')
        save_retrieval(folder / 'retrieval.json', diagnostics, pools)
        row['candidate_counts'] = [len(pool) for pool in pools.values()]

        row['stage'] = 'generation'
        published = {}
        generated = pilot.run_arm(selector, model, pools, analysis_goal, schema, context, folder,
                                  steps=steps, runtime_artifacts={'contract.table': frame},
                                  published=published, persist_observed_tables=persist_tables,
                                  statistics=statistics, statistical_assessment=statistics)
        row['timings']['generation_with_execution'] = generated['elapsed_seconds']
        row['timings']['operator_execution'] = sum(generated.get('observed_execution_seconds', {}).values())
        row['operators'] = [entry['operator'] for entry in generated['steps']]
        row['executed_operators'] = [entry['operator'] for entry in generated['steps']
                                     if str(entry['step_id']) in generated.get('observed_summaries', {})]
        row['dsl_generated'] = bool(generated.get('dsl_file'))
        static = generated.get('static', {})
        row['dsl_syntax_pass'] = static.get('checks', {}).get('syntax') == 'pass'
        row['dsl_static_pass'] = static.get('status') == 'pass'
        row['execution_success'] = 'result' in published
        if generated['status'] != 'generated':
            row['stage'] = generated.get('failed_stage', 'generation')
            row['failed_step'] = generated.get('failed_step')
            raise ValueError(generated['error'])
        if not row['dsl_static_pass']:
            row['stage'] = 'static_validation'
            raise ValueError(static.get('message', 'Static validation failed'))

        row['stage'] = 'answer_extraction'
        stage_start = time.perf_counter()
        names = tuple(dict.fromkeys(re.findall(r'@([A-Za-z_]\w*)\[', task['format'])))
        answer, answer_evidence = extract_evidence_answer(model, goal, published, {}, names,
                                                          origins=evidence_origins(steps, generated) if daeval else None)
        row['timings']['answer_extraction'] = time.perf_counter() - stage_start
        save(folder / 'answer_evidence.json', answer_evidence)
        row.update(status='success', stage='answered', answer=answer)
    except Exception as exc:
        row['error'] = f'{type(exc).__name__}: {exc}'
    finally:
        row['elapsed_seconds'] = time.perf_counter() - started
        row['usage'] = model.usage_snapshot() if model else {}
    save(folder / 'prediction.json', row)
    return row


def score_rows(rows, benchmark, method=METHOD):
    by_id = {spec.task_id: spec for spec in benchmark.load_eval_specs('dev')}
    predictions = [ResultSpec('infiagent', row['task_id'], method, row['status'], answer=row['answer'],
                              error=row.get('error')) for row in rows]
    official = evaluate_infiagent(predictions, [by_id[row['task_id']] for row in rows],
                                 evaluator_dir=benchmark.run_data_path.parent.parent)
    scores = official['task_metrics']
    assert [item['task_id'] for item in scores] == [row['task_id'] for row in rows]
    proportions = [item['correct_sub_questions'] / item['total_sub_questions'] for item in scores]
    total_labels = sum(item['total_sub_questions'] for item in scores)
    correct_labels = sum(item['correct_sub_questions'] for item in scores)
    correct_tasks = sum(item['task_strict_correct'] for item in scores)
    metrics = {'pasq': sum(proportions) / len(rows), 'abq': correct_tasks / len(rows),
               'uasq': correct_labels / total_labels, 'correct_tasks': correct_tasks,
               'correct_sub_questions': correct_labels, 'total_sub_questions': total_labels}
    return official, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--parallel', type=int, choices=range(1, 11), default=5)
    parser.add_argument('--data-root', type=Path, default=WORKSPACE / DATA_ROOT)
    parser.add_argument('--env-file', type=Path, default=WORKSPACE / '.env')
    parser.add_argument('--case-ids', type=int, nargs='+', help='Run selected frozen case IDs for targeted diagnosis.')
    parser.add_argument('--full-dev', action='store_true', help='Run all 257 official dev questions in source order.')
    parser.add_argument('--daeval', action='store_true', help='Use the compact DAEval registry, planning guidance and terminal lineage.')
    parser.add_argument('--statistics', action='store_true', help='Direct-O-Stat: enable existing statistical knowledge and observed features.')
    parser.add_argument('--persist-tables', action='store_true', help='Also retain intermediate observed table files; summaries are always logged.')
    args = parser.parse_args()
    if args.full_dev and args.case_ids:
        parser.error('--full-dev and --case-ids are mutually exclusive')
    method = 'Direct-O-Stat' if args.statistics else METHOD
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    progress('setup', 0, 1)
    load_dotenv(args.env_file, override=True)
    benchmark = InfiAgentBenchmark({'data_root': str(args.data_root.resolve())})
    questions = benchmark.run_data_path
    manifest = json.loads((pilot.ROOT / 'experiments/configs/infiagent_direct_o_50.json').read_text(encoding='utf-8'))
    cases = manifest['cases']
    if len(cases) != 50 or len({case['id'] for case in cases}) != 50 or sha256_file(questions) != manifest['questions_sha256']:
        raise ValueError('The frozen 50-task manifest does not match the official question file')
    if args.full_dev:
        public_rows = [json.loads(line) for line in questions.read_text(encoding='utf-8').splitlines() if line.strip()]
        cases = [{'id': int(row['id']), 'difficulty': str(row['level']).lower(),
                  'primary_concept': (row.get('concepts') or ['unknown'])[0],
                  'concepts': list(row.get('concepts') or [])} for row in public_rows]
        if len(cases) != 257 or len({case['id'] for case in cases}) != 257:
            raise ValueError('Expected 257 distinct official dev questions')
        manifest = {key: value for key, value in manifest.items() if key not in {'seed', 'strata'}}
        manifest.update(cases=cases, sample_size=len(cases), protocol='All official dev questions in original order; no filtering')
    if args.case_ids:
        requested = set(args.case_ids)
        if len(requested) != len(args.case_ids) or not requested.issubset({case['id'] for case in cases}):
            raise ValueError('Target case IDs must be unique and belong to the frozen cohort')
        cases = [case for case in cases if case['id'] in requested]
        manifest = {**manifest, 'cases': cases, 'targeted_diagnostic': True}

    from flowagent.schemas.model import EmbeddingConfig, LLMConfig
    llm_config, embed_config = LLMConfig(), EmbeddingConfig()
    configs = (llm_config, embed_config)
    registry_path = DAEVAL if args.daeval else pilot.REGISTRY
    registry = load_active_registry(registry_path)
    _, _, operators = load_library(registry_path)
    cards = {}
    for name, spec in registry['operators'].items():
        if spec.get('expose', True):
            cards[name] = {'card': _build_card(name, spec)}
            if 'function' in operators.get(name, {}):
                cards[name]['function'] = operators[name]['function']
    if set(cards) != set(operators) or any(not callable(c.get('function')) for c in cards.values()):
        raise RuntimeError("Selected operator registry did not load completely")
    config_path = output / 'run_config.json'
    config = {'method': method, 'model': llm_config.model, 'temperature': llm_config.temperature,
              'enable_thinking': llm_config.enable_thinking, 'embedding_model': embed_config.model,
              'model_endpoint_sha256': hashlib.sha256(llm_config.base_url.encode()).hexdigest(),
              'embedding_endpoint_sha256': hashlib.sha256(embed_config.base_url.encode()).hexdigest(),
              'parallel': args.parallel, 'statistics': args.statistics, 'statistical_assessment': args.statistics,
              'persist_tables': args.persist_tables, 'max_retries': 0,
              'registry_sha256': sha256_file(registry_path), 'library_operator_count': len(cards),
              'card_sha256': hashlib.sha256(json.dumps({n: i['card'] for n, i in cards.items()},
                                                      sort_keys=True, ensure_ascii=False).encode()).hexdigest(),
              'commit': os.getenv('ORX_COMMIT') or subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=WORKSPACE, text=True).strip(),
              'official_data_commit': benchmark.actual_commit(),
              'reply_mode': 'operator_json_compile_flowdsl', 'candidate_pool': 'global_top_8_union_category_top_8'}
    if config_path.exists() and json.loads(config_path.read_text(encoding='utf-8')) != config:
        raise ValueError('Checkpoint exists with a different frozen configuration')
    manifest_path = output / 'selection.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding='utf-8')) != manifest:
        raise ValueError('Checkpoint exists with a different task cohort')
    save(config_path, config)
    save(manifest_path, manifest)
    save(output / 'library.json', {name: item['card']['category'] for name, item in cards.items()})
    rows, pending = {}, []
    for case in cases:
        path = output / 'cases' / str(case['id']) / 'prediction.json'
        if path.is_file():
            rows[case['id']] = json.loads(path.read_text(encoding='utf-8'))
        else:
            pending.append(case)
    setup_model = ModelClient(*configs, max_retries=0)
    if pending:
        make_selector(cards, setup_model)
    setup_usage_file = output / 'setup_usage.json'
    setup_usage = Counter(json.loads(setup_usage_file.read_text(encoding='utf-8'))) if setup_usage_file.exists() else Counter()
    setup_usage.update(setup_model.usage_snapshot())
    save(setup_usage_file, setup_usage)
    progress('setup', 1, 1)
    progress('generation_execution', len(rows), len(cases))
    with ThreadPoolExecutor(max_workers=args.parallel) as pool:
        jobs = [pool.submit(run_task, case, output, questions, cards, configs, args.statistics, args.persist_tables, args.daeval) for case in pending]
        for job in as_completed(jobs):
            row = job.result()
            rows[row['id']] = row
            print(f"{row['task_id']} {row['stage']} ({row['elapsed_seconds']:.2f}s)", flush=True)
            progress('generation_execution', len(rows), len(cases))

    ordered = [rows[case['id']] for case in cases]
    with (output / 'predictions.jsonl').open('w', encoding='utf-8') as handle:
        for row in ordered:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')
    progress('evaluation', 0, len(cases))
    official, metrics = score_rows(ordered, benchmark, method)
    save(output / 'official_evaluation.json', official)
    metrics.update({key: sum(row[key] for row in ordered) for key in
                    ('dsl_generated', 'dsl_syntax_pass', 'dsl_static_pass', 'execution_success')})
    usage = Counter(setup_usage)
    for row in ordered:
        usage.update(row['usage'])
    save(output / 'summary.json', {**metrics, 'tasks': len(ordered), 'usage': usage,
         'final_invocation_wall_seconds': time.perf_counter() - started, 'resumed_tasks': len(cases) - len(pending)})
    progress('evaluation', len(cases), len(cases), metrics)
    print(json.dumps({"metrics": metrics, "usage": dict(usage)}), flush=True)
    print(f'Archived {len(rows)} cases at {output}', flush=True)


if __name__ == '__main__':
    main()
