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

from benchmarks.load_datasets import InfiAgentBenchmark, sha256_file
from evaluation.evaluators.load_evaluate import evaluate_infiagent
from experiments.pilots import grammar_pilot as pilot
from experiments.runners.schemas import ResultSpec
from flowagent.core.answer.evidence_answer import extract_evidence_answer
from flowagent.core.operator_retrieval.operator_selector import OperatorSelector
from flowagent.core.task_planning.category_planner import CategoryPlanner
from flowagent.library.library_loader_local import _build_card, load_active_registry, load_library
from flowagent.utils.llm_caller import ModelClient
from flowagent.core.flow_config import resolve, composition_options
from flowagent.core.trace.run_record import record, digest, phase
from flowagent.core.semantics.analytical_intent import extract_intent
from flowagent.core.semantics.composition import SemanticComposition


WORKSPACE = pilot.ROOT
DATA_ROOT = Path('data/raw')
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
    compact = {step: {**{key: value for key, value in detail.items() if key not in rankings},
                      "scores": {r["operator"]: r["score"] for r in detail["global_ranking"]},
                      "re_retrieved": False}
               for step, detail in diagnostics['steps'].items()}
    save(path, {'steps': compact, 'candidates': pools})


def run_task(case, output, questions, cards, model_configs, statistics=False, persist_tables=False, daeval=False, guide=False, variant="full", top_k=8, guidance="D3", effective=None):
    case_id = case['id']
    task_id = f'infiagent-{case_id}'
    folder = output / 'cases' / str(case_id)
    folder.mkdir(parents=True, exist_ok=True)
    effective = effective or resolve("infiagent",variant if guide else "direct-o-stat" if statistics else "direct-o",
                                     guidance=guidance,top_k=top_k)
    settings = dict(effective=effective, statistics=statistics, persist_tables=persist_tables, daeval=daeval, guide=guide, variant=variant, top_k=top_k, guidance=guidance)
    with record(folder / "manifest.json", task_id, "infiagent", settings) as run:
        run["registry_sha256"] = digest(DAEVAL if daeval else pilot.REGISTRY)
        row = _predict(case, questions, cards, model_configs, folder, **settings)
        run.update(status=row["status"], usage=row["usage"])
        return row


def _predict(case, questions, cards, model_configs, folder, statistics, persist_tables, daeval, guide, variant, top_k, guidance, effective):
    case_id = case["id"]
    task_id = f"infiagent-{case_id}"
    started = time.perf_counter()
    model = semantics = None
    row = {**case, 'task_id': task_id, 'status': 'error', 'stage': 'input', 'answer': None,
           'dsl_generated': False, 'dsl_syntax_pass': False, 'dsl_static_pass': False,
           'execution_success': False, 'operators': [], 'executed_operators': [], 'timings': {}}
    try:
        model = ModelClient(*model_configs, max_retries=0)
        states = {}
        task, goal, schema, context, frame = pilot.read_case(
            questions.parent, case_id, include_frame=True, metrics=row.setdefault("profile", {}),
            extended=guide and effective["profiling"]["extended_statistics"],states=states)
        row['stage'] = 'planning'
        stage_start = time.perf_counter()
        analysis_goal = GUIDANCE + goal if daeval else goal
        if guide:
            analysis_goal += (
                "\nPlan a compact result for EACH requested answer. Keep a branch terminal when its "
                "answer is needed after a later population change. For row counts count rows of the "
                "correct intermediate table, not the size of each group. For derived ratios specify "
                "which rows form the denominator. Marking rows preserves both populations, selecting "
                "only matches cannot support statistics on the complement. Do not discard a needed "
                "measure in a projection or replace a sample by its summary before testing it."
            )
        from flowagent.core.task_planning.output_plan import instructions, validate
        planning = effective.get("planning","B0")
        slots = list(dict.fromkeys(re.findall(r'@([A-Za-z_]\w*)\[', task['format'])))
        planner = CategoryPlanner(model)
        planner.output_prompt = instructions(planning,slots)
        capabilities = planner.plan_capabilities(analysis_goal, schema, context,
                                                sorted({item['card']['category'] for item in cards.values()}), operator_catalog=cards, semantic=guide,
                                                statistics=statistics)
        steps = planner.selection_steps(capabilities)
        requirements, terminals = validate(planning, slots, planner.last_attempt.get("parsed"), steps)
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
        pools = {step['step_id']: list(selector._build_soft_candidate_pool(step['capability'], step['category_hints'], top_k, top_k))
                 for step in steps}
        row['timings']['retrieval'] = time.perf_counter() - stage_start
        diagnostics = pilot.retrieval_diagnostics(selector, pools, steps, 'capability')
        for item in diagnostics["steps"].values():
            for branch in ("global", "category"):
                item.pop(branch + "_top8")
                item[branch + "_top" + str(top_k)] = [v["operator"] for v in item[branch + "_ranking"][:top_k]]
        save_retrieval(folder / 'retrieval.json', diagnostics, pools)
        row['candidate_counts'] = [len(pool) for pool in pools.values()]

        row['stage'] = 'generation'
        published = {}
        semantics = None
        if guide:
            intent, roles = extract_intent(goal, planner.last_attempt.get("parsed"), schema)
            scores = {sid: {v["operator"]: v["score"] for v in item["global_ranking"]}
                      for sid, item in diagnostics["steps"].items()}
            semantics = SemanticComposition(cards, {"contract.table": frame}, steps, intent, roles,
                                            **composition_options(effective), input_states=states,
                                            retrieval=scores, observation_trigger="decision")
            if effective.get("recovery","F0")!="F0":
                from flowagent.core.semantics.local_recovery import Recovery
                semantics.recovery=Recovery(effective["recovery"])
                semantics.trace["recovery"]=semantics.recovery.events
            if effective.get("dag_guidance") and semantics.backward:
                from flowagent.core.semantics.dag_guidance import demands
                semantics.flow_demands = demands(steps,terminals,slots)
                semantics.requirements = requirements
        generated = pilot.run_arm(selector, model, pools, analysis_goal, schema, context, folder,
                                  terminal_step_bindings=terminals,
                                  input_references={"df":"contract.table"} if terminals else None,
                                  steps=steps, semantics=semantics, runtime_artifacts=None if guide else {'contract.table': frame},
                                  published=published, persist_observed_tables=persist_tables,
                                  statistics=statistics, statistical_assessment=statistics)
        if statistics:
            row["profile"].update(statistics_time=generated.get("statistics_time",0),extended_statistics=True)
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

        if guide:
            row['stage'] = 'materialization'
            with phase("final"):
                for name, reference in generated["terminal_outputs"].items():
                    published[name] = semantics.result(reference)
            if not published:
                raise ValueError("No terminal outputs")
            row["execution_success"] = True
            save(folder / "observations.json", semantics.observer.events)
        row['stage'] = 'answer_extraction'
        stage_start = time.perf_counter()
        names = tuple(dict.fromkeys(re.findall(r'@([A-Za-z_]\w*)\[', task['format'])))
        answer, answer_evidence = extract_evidence_answer(model, goal, published, {}, names,
                                                          origins=evidence_origins(steps, generated) if daeval else None, compact=guide)
        row['timings']['answer_extraction'] = time.perf_counter() - stage_start
        save(folder / 'answer_evidence.json', answer_evidence)
        row.update(status='success', stage='answered', answer=answer)
    except Exception as exc:
        row['error'] = f'{type(exc).__name__}: {exc}'
    finally:
        if semantics is not None:
            obs = [e for e in semantics.observer.events if e["purpose"] != "result"]
            row["profile"].update(observation_time=sum(e["seconds"] for e in obs),
                                  observation_count=len(obs), cache_hits=semantics.observer.cache_hits)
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
    parser.add_argument("--extended-statistics", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--recovery",choices=["F0","F1","F2"])
    parser.add_argument("--dag-guidance",action=argparse.BooleanOptionalAction,default=None)
    parser.add_argument("--planning",choices=["B0","B1","B2"], default=None)
    parser.add_argument("--confirmation",action="store_true")
    parser.add_argument("--guidance", choices=["D0","D1","D2","D3"], default=None)
    parser.add_argument('--guide','--flowagent', action='store_true', help='Use bidirectional composition with selective observation.')
    parser.add_argument("--variant", choices=["full", "no_backward", "no_effects", "no_observation","no_guidance","no_recovery"], default="full")
    parser.add_argument("--top-k", type=int, choices=[3, 5, 8, 10], default=8)
    args = parser.parse_args()
    if not args.guide and args.variant != "full":
        parser.error("Ablation requires --guide")
    if args.guide and not args.daeval:
        parser.error('FlowAgent requires --daeval')
    if args.guide and args.statistics:
        if args.extended_statistics is False:
            parser.error("Conflicting statistics options")
        args.extended_statistics, args.statistics = True, False
    key = args.variant if args.guide else "direct-o-stat" if args.statistics else "direct-o"
    effective = resolve("infiagent", key, extended=args.extended_statistics,
                        guidance=args.guidance, top_k=args.top_k)
    if args.variant=="no_recovery" and args.recovery not in (None,"F0"):
        parser.error("Recovery disabled for this arm")
    if (args.planning or args.recovery or args.dag_guidance is not None) and not args.guide:
        parser.error("Planning variants require --guide")
    if args.guide:
        if args.recovery is not None:
            effective["recovery"] = args.recovery
        if args.dag_guidance is not None:
            effective["dag_guidance"] = args.dag_guidance and effective["semantics"]["backward"]
        effective["planning"] = args.planning or effective.get("planning","B0")
    args.guidance = effective["semantics"]["guidance"] or "D0"
    if args.full_dev and args.case_ids:
        parser.error('--full-dev and --case-ids are mutually exclusive')
    method = 'Direct-O-Stat' if args.statistics else METHOD
    if args.guide:
        method = 'FlowAgent'
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    progress('setup', 0, 1)
    load_dotenv(args.env_file, override=True)
    benchmark = InfiAgentBenchmark({'data_root': str(args.data_root.resolve())})
    questions = benchmark.run_data_path
    manifest = json.loads((pilot.ROOT / 'configs/experiments/infiagent_direct_o_50.json').read_text(encoding='utf-8'))
    cases = manifest['cases']
    if len(cases) != 50 or len({case['id'] for case in cases}) != 50 or sha256_file(questions) != manifest['questions_sha256']:
        raise ValueError('The frozen 50-task manifest does not match the official question file')
    if args.confirmation and (args.full_dev or args.case_ids or not args.guide):
        parser.error("Confirmation is an isolated FlowAgent subset")
    if args.full_dev or args.confirmation:
        public_rows = [json.loads(line) for line in questions.read_text(encoding='utf-8').splitlines() if line.strip()]
        cases = [{'id': int(row['id']), 'difficulty': str(row['level']).lower(),
                  'primary_concept': (row.get('concepts') or ['unknown'])[0],
                  'concepts': list(row.get('concepts') or [])} for row in public_rows]
        if len(cases) != 257 or len({case['id'] for case in cases}) != 257:
            raise ValueError('Expected 257 distinct official dev questions')
        manifest = {key: value for key, value in manifest.items() if key not in {'seed', 'strata'}}
        manifest.update(cases=cases, sample_size=len(cases), protocol='All official dev questions in original order; no filtering')
    if args.confirmation:
        fixed = json.loads((pilot.ROOT / "configs/experiments/batch2_confirmation.json").read_text())
        if fixed["questions_sha256"] != sha256_file(questions):
            raise ValueError("Changed confirmation data")
        cases = [case for case in cases if case["id"] in fixed["ids"]]
        if len(cases)!=12:
            raise ValueError("Confirmation sample mismatch")
        manifest.update(cases=cases,sample_size=len(cases),protocol=fixed["rule"])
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
              'reply_mode': 'operator_json_compile_flowdsl', 'candidate_pool': f'global_top_{args.top_k}_union_category_top_{args.top_k}', 'variant': args.variant}
    config.update(effective=effective, guidance=effective["semantics"]["guidance"], revision_verified=False,
                  observation_budget=effective["observation"]["budget"],trigger=effective["observation"]["trigger"])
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
            saved = json.loads(path.read_text(encoding="utf-8"))
            if saved.get("id") != case["id"] or saved.get("task_id") != f"infiagent-{case['id']}":
                raise ValueError("Mismatched saved case")
            rows[case["id"]] = saved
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
        jobs = [pool.submit(run_task, case, output, questions, cards, configs, args.statistics, args.persist_tables, args.daeval, args.guide, args.variant, args.top_k, args.guidance, effective) for case in pending]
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
