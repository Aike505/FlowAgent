"""Run one PARROT task. Direct-O is unchanged unless a research option is supplied."""

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
from dotenv import load_dotenv

from benchmarks.load_datasets import ParrotBenchmark, create_benchmark
from experiments.pilots.grammar_pilot import retrieval_diagnostics, run_arm, write_json
from experiments.runners.schemas import Artifact, ResultSpec
from flowagent.core.execution.executor import DSLExecutor
from flowagent.core.operator_retrieval.operator_selector import OperatorSelector
from flowagent.core.table_summary import get_table_summary, planning_schema, serialize_table_summary
from flowagent.core.task_planning.category_planner import CategoryPlanner
from flowagent.library.library_loader_local import _build_card, configured_registry, load_active_registry, load_library
from flowagent.utils.llm_caller import ModelClient
from flowagent.core.trace.run_record import record, digest, phase as cost_phase


ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT / 'data/raw'


def phase(name):
    print('::orx:: ' + json.dumps({'phase': name, 'step': 0, 'of': 1, 'unit': 'task'}), flush=True)


def finish_result(mode, terminal, output, operators, tables, report):
    """Reuse β, replay the serialized program, or audit both without consulting a target."""
    has_terminal = isinstance(terminal, pd.DataFrame)
    if mode == "reuse":
        if not has_terminal:
            raise ValueError("Missing terminal DataFrame")
        report["execution_seconds"] = 0.0  # extra replay only; materialization is timed separately
        return terminal
    if mode == "paired":
        report["pair"] = {"status": "unpaired"}
        report["terminal_status"] = "available" if has_terminal else "unavailable"
        if has_terminal:
            terminal.to_csv(output / "terminal.csv", index=False)
    report["stage"] = "full_dsl_execution"
    started = time.perf_counter()
    executor = DSLExecutor(operators, healing_mode="off", bounded_recovery=False)
    report["replay_status"] = "failed"
    try:
        final = executor.run((output / "workflow.flowdsl").read_text(encoding="utf8"),
                             tables={name: table.copy(deep=True) for name, table in tables.items()})
    finally:
        report["execution_seconds"] = time.perf_counter() - started
    if not isinstance(final.get("result"), pd.DataFrame):
        raise ValueError("DSL did not return a result DataFrame")
    report["replay_status"] = "succeeded"
    if mode == "paired" and has_terminal:
        try:
            pd.testing.assert_frame_equal(terminal, final["result"], check_exact=True,
                                          check_index_type=True, check_column_type=True)
            status = "equal"
        except AssertionError:
            status = "different"
        report["pair"]["status"] = status
    return final["result"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--task-id', default='parrot-dev-1fd3b56f')
    parser.add_argument('--split', choices=('dev', 'test'), default='dev')
    parser.add_argument('--data-root', type=Path, default=DATA_ROOT)
    parser.add_argument('--semantics', choices=['structure', 'post', 'guide'])
    parser.add_argument('--state', choices=['predict', 'selective', 'observe'], default='observe')
    parser.add_argument('--generation', choices=['direct', 'bnf'], default='direct')
    parser.add_argument('--result-mode', choices=['replay', 'reuse', 'paired'], default='replay')
    parser.add_argument('--contract-knowledge', type=Path,
                        help="Enable hybrid state inference using offline semantic card extensions")
    parser.add_argument('--observation-trigger', choices=['schema', 'decision', 'needs', 'contract'], default='decision',
                        help='For selective observation, choose schema, decision, model needs or declared contract reads.')
    parser.add_argument('--contract-bindings', type=Path,
                        help='Optional partial candidate bindings JSON by step and candidate, for contract only.')
    parser.add_argument('--compact-binding', action='store_true',
                        help='Reuse profile column lists and skip hybrid predictions without consumers.')
    parser.add_argument('--capture-only', action='store_true', help='Stop after planning and retrieval')
    parser.add_argument('--observation-budget', type=int, default=4)
    parser.add_argument('--semantic-weight', type=float, default=0.0)
    parser.add_argument('--freeze-decisions', action='store_true',
                        help='Capture pre-selection sort decisions from Direct structure predict with zero reranking.')
    parser.add_argument('--column-dictionary', type=Path,
                        help='Optional source metadata: JSON mapping input table to {column: description}; no task labels.')
    parser.add_argument('--reselect', action='store_true',
                        help='Allow one local selection after a proven single-key sort conflict.')
    parser.add_argument("--paper-method")
    parser.add_argument("--paper-settings", type=json.loads)
    parser.add_argument("--extended-statistics",action=argparse.BooleanOptionalAction,default=None)
    parser.add_argument("--variant", choices=["full", "no_backward", "no_effects", "no_observation", "no_guidance"], default="full")
    args = parser.parse_args()
    if args.variant != "full" and (args.semantics != "guide" or args.state != "selective"
                                  or args.observation_trigger != "decision"):
        parser.error("Ablations require selective Guide with decision trigger")
    if args.paper_method:
        from .parrot_paper import METHODS
        if (args.paper_method not in METHODS or not args.paper_settings or os.environ.get("FA_CAPTURE")
                or args.contract_bindings or args.column_dictionary or args.capture_only or args.contract_knowledge
                or args.freeze_decisions or args.result_mode != "reuse" or args.state != "selective"
                or args.semantics != "guide"):
            parser.error("Independent paper runs require fresh public inputs and selective guide/reuse")
    if args.capture_only and (not args.semantics or os.getenv("FA_CAPTURE")):
        parser.error("--capture-only requires --semantics and no FA_CAPTURE")
    if args.observation_trigger == 'contract' and (args.semantics != 'guide' or args.state != 'selective'):
        parser.error('--observation-trigger contract requires --state selective and --semantics guide')
    if args.contract_bindings and args.state != 'selective':
        parser.error('--contract-bindings requires --state selective')
    if args.contract_knowledge and (args.semantics != 'guide' or args.state == 'observe'):
        parser.error('--contract-knowledge requires --semantics guide and --state predict or selective')
    if args.observation_trigger == 'needs' and (not args.contract_knowledge or args.state != 'selective'):
        parser.error('--observation-trigger needs requires --state selective and --contract-knowledge')
    if args.reselect and args.semantics not in ("post", "guide"):
        parser.error('--reselect requires --semantics post or guide')
    if args.freeze_decisions and (args.semantics, args.generation, args.state, args.semantic_weight) != (
            'structure', 'direct', 'predict', 0):
        parser.error('--freeze-decisions requires --semantics structure --generation direct --state predict --semantic-weight 0')
    if not args.semantics and (args.state != 'observe' or args.generation != 'direct' or args.semantic_weight):
        parser.error('use --semantics for the shared state and generation controls')
    if args.observation_budget < 0:
        parser.error('--observation-budget must be nonnegative')
    if args.column_dictionary and not args.semantics:
        parser.error('--column-dictionary is only supported for the semantic protocol')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    if not args.paper_method:
        load_dotenv(ROOT / '.env', override=False)
    elif os.getenv('FA_CAPTURE'):
        parser.error('Independent runs cannot use a captured plan')
    with record(output / "manifest.json", args.task_id, "parrot", vars(args)) as run:
        if args.paper_method:
            from .parrot_paper import Sandbox
            settings = args.paper_settings
            with Sandbox(settings["image"], settings["timeout"]) as worker:
                return _run(args, output, run, worker)
        return _run(args, output, run)


def _run(args, output, run, worker=None):
    benchmark = create_benchmark('parrot', {'data_root': str(args.data_root), 'run_dir': str(output)})
    selection = {"task_id": args.task_id} if isinstance(benchmark, ParrotBenchmark) else {}
    task = next(item for item in benchmark.load_tasks(args.split, **selection) if item.task_id == args.task_id)
    from flowagent.core.flow_config import resolve, composition_options
    from flowagent.core.table_profile import TableProfile, read_frame
    tables = {item.name: read_frame(item.uri) for item in task.inputs}
    if worker:
        worker.load(task)
    native = args.paper_method and args.paper_method != "FlowAgent"
    config = None if native else resolve("parrot",args.variant if args.semantics else "direct-o",
                                         extended=args.extended_statistics,budget=args.observation_budget)
    profiles = {} if native else {name:TableProfile.build(table,name,extended=config["profiling"]["extended_statistics"])
                                   for name,table in tables.items()}
    summaries = {name:p.summary for name,p in profiles.items()}
    schema = {name:p.planning() for name,p in profiles.items()}
    if args.column_dictionary:
        dictionary = json.loads(args.column_dictionary.read_text(encoding="utf8"))
        for name, comments in dictionary.items():
            if name not in schema or not isinstance(comments, dict) or not comments.keys() <= set(schema[name]["columns"]):
                raise ValueError(f"Unknown table or column in source dictionary: {name}")
            schema[name]["column_comments"] = comments
            for col in summaries[name]["columns"]:
                if col["name"] in comments:
                    col["comment"] = comments[col["name"]]
    context = '\n\n'.join(serialize_table_summary(summary) for summary in summaries.values())
    registry_path = configured_registry(ROOT / 'configs/experiments/default.yaml')
    run["registry_sha256"] = digest(registry_path)
    run["assets"] = {key: digest(path) for key, path in vars(args).items()
                     if key in {"contract_knowledge", "column_dictionary", "contract_bindings"} and path}
    run["inputs"] = {item.name: digest(item.uri) for item in task.inputs}
    if not native:
        registry = load_active_registry(registry_path)
        _, _, operators = load_library(registry_path)
        cards = {name: {'card': _build_card(name, spec), 'function': operators[name]['function']}
                 for name, spec in registry['operators'].items() if spec.get('expose', True)}
    model = ModelClient(max_retries=0)
    report = {'task_id': args.task_id, 'method': 'Direct-O', 'registry': str(registry_path.relative_to(ROOT)),
              'model': model.llm_conf.model, 'embedding_model': model.embed_conf.model,
              'status': 'failed', 'stage': 'planning'}
    if config:
        report["effective"] = config
        report["profiling"] = {k:v.metrics for k,v in profiles.items()}
    if args.semantics:
        report['method'] = f"{args.generation}-{args.state}-{args.semantics}"
    if args.observation_trigger == 'contract':
        report['method'] += '-contract'
    inference = None
    if args.contract_knowledge:
        from flowagent.core.semantics.contract_knowledge import load_knowledge
        from flowagent.core.semantics.state_inference import HybridInference
        knowledge = load_knowledge(args.contract_knowledge, registry_path)
        inference = HybridInference(model, knowledge, {f"contract.{k}": v for k, v in summaries.items()})
        report['method'] += '-hybrid'
        if args.observation_trigger == 'needs':
            report['method'] += '-needs'
        report['contract_knowledge'] = str(args.contract_knowledge)
    report['result_mode'] = args.result_mode
    if worker:
        method = args.paper_method
        settings = args.paper_settings
        model.call_budget = (settings["flow_calls"] if method == "FlowAgent" else
                             settings["agent"]["calls"] if method == "Pipeline-Agent" else 1)
        report.update(method=method, call_budget=model.call_budget, retries=0, protocol="independent")
        if method != "FlowAgent":
            from .parrot_paper import generate
            history = []
            started = time.perf_counter()
            report.update(stage="generation_execution", result_mode="isolated")
            try:
                csv, names = generate(method, task, tables, model, worker, settings["agent"], history)
                (output / "output.csv").write_bytes(csv.encode("utf8"))
                report.update(status="success", stage="completed", operators=names)
            except (ValueError, TypeError, KeyError, TimeoutError) as exc:
                report["error"] = f"{type(exc).__name__}: {exc}"
            report.update(usage=model.usage_snapshot(), elapsed_seconds=time.perf_counter()-started,
                          feedback_errors=sum("error" in h.get("observation", {}) for h in history))
            write_json(output / "run.json", report)
            write_json(output / "review.json", {"history": history})
            run.update(report=report, files={f: digest(output / f) for f in ("review.json", "output.csv")
                                             if (output / f).exists()})
            return score_saved(benchmark, args, output, report, {})
    started = time.perf_counter()
    observed = {}
    generation = {}
    try:
        phase('planning')
        t = time.perf_counter()
        planner = CategoryPlanner(model)
        frozen = os.environ.get("FA_CAPTURE") if args.semantics else None
        if frozen:
            report["shared_capture"] = True
            plan_file = Path(frozen) / "planning.json"
            if not plan_file.exists():
                raise ValueError("Shared planning failed")
            plan = json.loads(plan_file.read_text(encoding="utf8"))
            if plan["instruction"] != task.instruction or Path(frozen).parent.name != task.task_id:
                raise ValueError("Shared plan input mismatch")
            index = Path(frozen) / "manifest.json"
            if index.exists():
                origin = json.loads(index.read_text(encoding="utf8"))
                if (origin["inputs"] != run["inputs"] or origin["registry_sha256"] != run["registry_sha256"]
                        or any(digest(Path(frozen) / f) != origin["files"][f]
                               for f in ("planning.json", "retrieval.json"))):
                    raise ValueError("Shared capture evidence changed")
            steps = plan["steps"]
            planner.last_attempt = plan["attempt"]
            write_json(output / "planning.json", plan)
        else:
            capabilities = planner.plan_capabilities(task.instruction, schema, context,
                                                    sorted({v['card']['category'] for v in cards.values()}), operator_catalog=cards,
                                                    semantic=bool(args.semantics))
            steps = planner.selection_steps(capabilities)
            write_json(output / 'planning.json', {'instruction': task.instruction, 'summaries': summaries,
                                                  'steps': steps, 'attempt': planner.last_attempt,
                                                  **({'source_schema': {n: {'columns': s['columns'], 'column_comments': s.get('column_comments', {})}
                                                                         for n, s in schema.items()}} if args.semantics else {})})
        if args.contract_bindings:
            bindings = json.loads(args.contract_bindings.read_text(encoding='utf8'))
            if not isinstance(bindings, dict) or set(bindings) - {str(s['step_id']) for s in steps}:
                raise ValueError("Expected contract bindings keyed by known step IDs")
            for step in steps:
                step['candidate_bindings'] = bindings.get(str(step['step_id']), {})
            write_json(output / 'contract_bindings.json', bindings)
        report['planning_seconds'] = time.perf_counter() - t
        if not steps or any(not step['capability'] for step in steps):
            raise ValueError('Missing model-generated capability steps')
        report['stage'] = 'retrieval'
        phase('retrieval')
        t = time.perf_counter()
        selector = OperatorSelector(cards, model, retrieval_mode='card_similarity', frozen_candidates=bool(frozen))
        selector.compact_binding = args.compact_binding
        selector.card_grounded_only = True
        selector.allow_json_repair = False
        if frozen:
            record = Path(frozen) / "retrieval.json"
            if not record.exists():
                raise ValueError("Shared retrieval failed")
            retrieval = json.loads(record.read_text(encoding="utf8"))
            retrieval["steps"] = {step["step_id"]: retrieval["steps"][str(step["step_id"])] for step in steps}
            pools = {sid: item["final_candidates"] for sid,item in retrieval["steps"].items()}
        else:
            queries = list(dict.fromkeys(step['capability'] for step in steps))
            vectors = model.embed(queries)
            if len(vectors) != len(queries):
                raise ValueError('Incomplete query embeddings')
            selector._query_vectors = dict(zip(queries, np.asarray(vectors, dtype=float), strict=True))
            selector._query_embedding_attempted = set(queries)
            pools = {step['step_id']: list(selector._build_soft_candidate_pool(step['capability'], step['category_hints']))
                     for step in steps}
            retrieval = retrieval_diagnostics(selector, pools, steps, 'capability')
        write_json(output / 'retrieval.json', retrieval)
        report['retrieval_seconds'] = time.perf_counter() - t
        if args.capture_only:
            report.update(status="captured", usage=model.usage_snapshot())
            run.update(report=report, files={name: digest(output / name)
                                            for name in ("planning.json", "retrieval.json")})
            write_json(output / "run.json", report)
            return
        report['stage'] = 'generation_execution'
        phase('generation_execution')
        sources = {f'contract.{name}': table for name, table in tables.items()}
        semantics = None
        if args.semantics:
            from flowagent.core.semantics.analytical_intent import extract_intent
            from flowagent.core.semantics.composition import SemanticComposition

            intent, roles = extract_intent(task.instruction, planner.last_attempt.get('parsed'), schema)
            scores = {sid: {r['operator']: r['score'] for r in item['global_ranking']}
                      for sid, item in retrieval['steps'].items()}
            options = composition_options(config)
            if args.variant=="full":
                options.update(mode=args.semantics,policy=args.state)
            semantics = SemanticComposition(cards, sources, steps, intent, roles,
                                            **options, input_states={p.state.ref:p.state for p in profiles.values()},
                                            weight=args.semantic_weight,
                                            retrieval=scores, observation_trigger=args.observation_trigger,
                                            reselect=args.reselect, inference=inference)
        if worker:
            semantics.observer.execute = worker.observe
        generation = run_arm(selector, model, pools, task.instruction, schema, context, output,
                             steps=steps, runtime_artifacts=sources if args.state == 'observe' else None,
                             direct_dsl=args.generation == 'bnf', semantics=semantics,
                             input_references={name: f'contract.{name}' for name in tables},
                             persist_observed_tables=False, published=observed, require_connected_result=True,
                             freeze_task_id=task.task_id if args.freeze_decisions else None)
        if generation['status'] == 'deferred':
            report.update(status='deferred', stage='observation', pending_step=generation['pending_step'],
                          replay_status='not_started')
        if generation['status'] != 'generated':
            raise ValueError(generation.get('error', 'Generation failed'))
        if generation.get('static', {}).get('status') != 'pass':
            raise ValueError('Generated DSL failed static validation')
        terminal = observed.get("result")
        if semantics and args.result_mode != 'replay' and terminal is None:
            report['stage'] = 'materialize_result'
            t = time.perf_counter()
            try:
                with cost_phase("final"):
                    terminal = semantics.result(generation['terminal_outputs']['result'])
            except Exception as exc:
                report['terminal_error'] = f'{type(exc).__name__}: {exc}'
                if args.result_mode != 'paired':
                    raise
            finally:
                report['materialization_seconds'] = time.perf_counter() - t
                write_json(output / 'review.json', generation)
        with cost_phase("replay"):
            result_table = finish_result(args.result_mode, terminal, output, operators, tables, report)
        if worker:
            csv = worker.send({"finish": generation["terminal_outputs"]["result"]})["csv"]
            (output / "output.csv").write_bytes(csv.encode("utf8"))
        else:
            result_table.to_csv(output / "output.csv", index=False)
        report.update(status='success', stage='completed', output_shape=list(result_table.shape))
    except Exception as exc:
        report['error'] = f'{type(exc).__name__}: {exc}'
    report['elapsed_seconds'] = time.perf_counter() - started
    report['usage'] = model.usage_snapshot()
    run.update(report=report, capture=os.environ.get("FA_CAPTURE"),
               files={name: digest(output / name) for name in
                      ("planning.json", "retrieval.json", "contract_bindings.json", "workflow.flowdsl", "review.json",
                       "output.csv", "terminal.csv")
                      if (output / name).exists()})
    write_json(output / 'run.json', report)

    # Load reference chain and target only after prediction and execution finish.
    phase('evaluation')
    if not args.capture_only:
        score_saved(benchmark, args, output, report, generation)


def score_saved(benchmark, args, output, report, generation):
    selection = {"task_id": args.task_id} if isinstance(benchmark, ParrotBenchmark) else {}
    spec = next(item for item in benchmark.load_eval_specs(args.split, **selection) if item.task_id == args.task_id)
    success = report['status'] == 'success'
    artifact = Artifact('result_file', 'output.csv', '', metadata={'required_name': 'output.csv'})
    result = ResultSpec('parrot', args.task_id, report['method'] if args.semantics else 'direct-o-status', 'success' if success else 'error',
                        artifacts=(artifact,) if success else (), error=report.get('error'),
                        trace={'execution_success': success,
                               'parrot_operators': report.get('operators', [step['operator'] for step in generation.get('steps', [])])})
    score = benchmark.evaluate([result], [spec])
    if args.result_mode == "paired":
        from dataclasses import replace
        # Score the online table independently even if the independent replay fails.
        # The shared evaluator sees the original target only after both paths stop.
        has_terminal = (output / "terminal.csv").is_file()
        report.setdefault("pair", {"status": "unpaired"})
        report.setdefault("terminal_status", "available" if has_terminal else "unavailable")
        report.setdefault("replay_status", "failed" if not success else "succeeded")
        terminal_artifact = Artifact('result_file', 'terminal.csv', '', metadata={'required_name': 'output.csv'})
        terminal_result = replace(result, status='success' if has_terminal else 'error',
                                  artifacts=(terminal_artifact,) if has_terminal else (),
                                  trace={**result.trace, 'execution_success': has_terminal},
                                  error=None if has_terminal else report.get('terminal_error', 'Missing terminal DataFrame'))
        terminal_score = benchmark.evaluate([terminal_result], [spec])
        write_json(output / 'terminal_evaluation.json', terminal_score)
        report['terminal_metrics'] = {name: terminal_score.get(name) for name in ('EA', 'PV')}
        report['pair_availability'] = ('both' if success and has_terminal else 'replay-only' if success
                                       else 'terminal-only' if has_terminal else 'neither')
        if success and has_terminal and report["pair"]["status"] != "unpaired":
            pair = replace(spec, private_assets=(str(output / "terminal.csv"),))
            report["pair"]["export_equivalent"] = bool(benchmark.evaluate([result], [pair])["EA"])
        write_json(output / "run.json", report)
    if (report.get("protocol") == "independent" and not success) or (
            not report.get("operators") and (not generation.get('dsl_file')
                                             or generation.get('static', {}).get('status') != 'pass')):
        score['partial_operator_overlap'] = score['OA']
        score['OA'] = None
        score['OA_scored_tasks'] = 0
    write_json(output / 'evaluation.json', score)
    metrics = {name: score[name] for name in ('EA', 'PV', 'OA') if score.get(name) is not None}
    print('::orx:: ' + json.dumps({'phase': 'evaluation', 'step': 1, 'of': 1, 'unit': 'task', 'm': metrics}), flush=True)
    print(json.dumps({'run': report, 'evaluation': score}, ensure_ascii=False, default=str), flush=True)


if __name__ == '__main__':
    main()
