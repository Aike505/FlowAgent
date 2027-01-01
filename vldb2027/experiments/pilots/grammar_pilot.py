"""
单子流程 DSL 对照实验：直接算子选择 vs 子流程级局部文法特化。
共享公开题目、能力步骤、候选算子池和模型；默认 DSL-only 入口保留历史 JSON 特化路径。
默认使用 InfiAgent-DABench dev ID 6 及当前 default 注册表。
"""

import argparse
import json
import re
import time
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/raw/infiagent/repo/examples/DA-Agent/data"
REGISTRY = ROOT / "flowagent/library/operator_library/default/registry.yaml"
CASE_ID = 6


def rebind_observed_parameters(model, intent, context, card, proposal, error):
    """Ask for parameters only. The compiled operator and artifact bindings stay fixed."""
    from flowagent.utils.operator_utils import format_operator_signatures

    name = proposal["operator"]
    contract = format_operator_signatures({name: {"card": card}})
    prompt = (
        "# Repair parameters of one failed operator call\n"
        f"Current step intent: {intent}\n"
        f"Observed input:\n{context}\n"
        f"Operator contract:\n{contract}\n"
        f"Original call: {json.dumps(proposal, ensure_ascii=False)}\n"
        f"Official execution error: {json.dumps(error, ensure_ascii=False)}\n"
        "Check the failing parameter against columns available when that parameter executes. "
        "Names created by later parameters are unavailable to earlier parameters. "
        "Keep earlier input columns needed by later parameters. You may omit an optional "
        "parameter if its default preserves the step intent. Fix the reported error while "
        "preserving all actions required by this step. Do not repeat the failing parameters. "
        'Return only JSON with keys "suggested_params" and "parameter_reason" (both objects).'
    )
    try:
        response = model.call(prompt)
        fenced = re.fullmatch(r"\s*```(?:json)?\s*\n([\s\S]*?)\n```\s*", response, flags=re.IGNORECASE)
        value = json.loads(fenced[1] if fenced else response)
    except (TypeError, ValueError):
        return None
    if not isinstance(value, dict) or set(value) != {"suggested_params", "parameter_reason"}:
        return None
    params, reasons = value["suggested_params"], value["parameter_reason"]
    allowed = {p["name"] for p in card.get("parameter_schema", []) if isinstance(p, dict)}
    if (not isinstance(params, dict) or not set(params) <= allowed or not isinstance(reasons, dict)
            or not all(isinstance(text, str) for text in reasons.values())):
        return None
    return value


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")


def read_case(data, case_id=CASE_ID, *, include_frame=False, metrics=None, extended=False, states=None):

    rows = [json.loads(line) for line in (data / "da-dev-questions.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    task = next(row for row in rows if row["id"] == case_id)
    from flowagent.core.table_profile import TableProfile, read_frame
    frame = read_frame(data / "da-dev-tables" / task["file_name"])
    profile = TableProfile.build(frame, "table",extended=extended)
    if metrics is not None:
        metrics.update(profile.metrics)
    if states is not None:
        states[profile.state.ref] = profile.state
    schema = {"table": profile.planning()}
    context = profile.prompt()
    # Only official public fields; no sample-specific interpretation or hints.
    parts = [task["question"].strip()]
    if task.get("constraints"):
        parts.append("Constraints:\n" + task["constraints"].strip())
    if task.get("format"):
        parts.append("Answer format:\n" + task["format"].strip())
    goal = "\n\n".join(parts)
    return (task, goal, schema, context, frame) if include_frame else (task, goal, schema, context)


def recall_once(selector, steps):
    """Use the existing hierarchical retrieval and freeze per-step Top-K."""
    selector.card_grounded_only = True
    selector._query_vectors = {}
    selector._query_embedding_attempted = set()
    selector._prepare_query_batch(steps, {}, {})
    pools = {}
    for step in steps:
        intent, hints = step["intent"], step["category_hints"]
        candidates = selector._build_soft_candidate_pool(intent, hints)
        pools[step["step_id"]] = list(candidates)
    return pools


def retrieval_diagnostics(selector, pools, steps, query_field="intent"):
    """Record actual scores and both retrieval branches for the selected pilot."""
    from flowagent.utils.operator_utils import format_retrieval_text

    cards = selector.all_operators
    vectors = {name: data["embedding"] for name, data in cards.items() if name != "load_table"}
    documents = {name: format_retrieval_text(data["card"]) for name, data in cards.items()}
    diagnostics = {}
    for step in steps:
        sid, query = step["step_id"], step[query_field]
        ranking = selector._calculate_similarity(selector._query_vectors[query], vectors)
        category = [(name, score) for name, score in ranking
                    if cards[name]["card"]["category"] in step["category_hints"]]
        diagnostics[sid] = {
            "intent": step["intent"],
            "query": query,
            "query_field": query_field,
            "category_hints": step["category_hints"],
            "global_ranking": [{"rank": i, "operator": name, "score": score}
                               for i, (name, score) in enumerate(ranking, 1)],
            "category_ranking": [{"rank": i, "operator": name, "score": score}
                                 for i, (name, score) in enumerate(category, 1)],
            "global_top8": [name for name, _ in ranking[:8]],
            "category_top8": [name for name, _ in category[:8]],
            "final_candidates": pools[sid],
        }
    return {"representation": "name_description_parameter_names_descriptions",
            "index_documents": documents,
            "index_text_chars": sum(map(len, documents.values())),
            "steps": diagnostics}


def compile_flow(steps, output_port, terminal_outputs=None, input_references=None):
    from flowagent.core.dsl.generation import _flow

    inputs = {"df": "contract.table"} if input_references is None else input_references
    subtask = {"id": "S1", "flow": "analysis_subflow", "inputs": inputs}
    outputs = terminal_outputs or {"result": f'step_{steps[-1]["step_id"]}.{output_port}'}
    selection = {"status": "pass", "steps": steps, "output_bindings": outputs}
    lines = ["analysis analysis_subflow {", *_flow(subtask, selection, None),
             "  main {", "    r1 = run analysis_subflow(" + ', '.join(f'{k}={v}' for k, v in inputs.items()) + ")",
             '    return {' + ', '.join(f'{name}: r1.{name}' for name in outputs) + '}', "  }", "}"]
    return "\n".join(lines) + "\n"


def assemble_generated_flow(statements, last_step_id, output_port, inputs=None, terminal_outputs=None):
    """Wrap the model's untouched operator statements in the common pilot shell."""
    inputs = {"df": "contract.table"} if inputs is None else inputs
    outputs = terminal_outputs or {"result": f"step_{last_step_id}.{output_port}"}
    arguments = ", ".join(f"{k}={v}" for k, v in inputs.items())
    return ("analysis analysis_subflow {\n  flow analysis_subflow(" + ", ".join(inputs) + ") {\n"
            + "\n".join(statements)
            + "\n    return {" + ", ".join(f"{k}: {v}" for k, v in outputs.items()) + "}\n"
            + "  }\n  main {\n    r1 = run analysis_subflow(" + arguments + ")\n"
            + "    return {" + ", ".join(f"{k}: r1.{k}" for k in outputs) + "}\n  }\n}\n")


def choose_sort(model, goal, context, options, revision):
    """Both interfaces get one identical choice over the same surviving tuples."""
    choices = [{"key": b.key, "ascending": b.ascending} for b in options]
    prompt = (f"Request: {goal}\\nTable: {context}\\nRejected: {json.dumps(revision)}\\n"
              f"Options: {json.dumps(choices, ensure_ascii=False)}\\n"
              "Return just one zero-based option index or -1 if none is suitable.")
    answer = model.call(prompt).strip()
    if answer.isdecimal() and int(answer) < len(options):
        return options[int(answer)]
    return None


def normalize_json_binding(card, inputs, params):
    """Move declared argument literals out of the port map, rejecting ambiguous values."""
    ports = {p["name"] for p in card.get("input_ports", ())}
    args = {p["name"] for p in card.get("parameter_schema", ())}
    inputs, params = dict(inputs), dict(params)
    for key in sorted((args & inputs.keys()) - ports):
        if key not in params:
            params[key] = inputs.pop(key)
            continue
        if json.dumps(inputs[key], sort_keys=True) != json.dumps(params[key], sort_keys=True):
            raise ValueError(f"Ambiguous values for argument {key}")
        del inputs[key]
    # Null on a non-nullable optional argument means no override. Explicit
    # nullable defaults (e.g. full precision) are preserved.
    for spec in card.get("parameter_schema", ()):
        k = spec["name"]
        if (spec.get("optional") and spec.get("default") is not None
                and spec.get("type") in ("str", "int", "float", "bool")
                and k in params and params[k] is None):
            del params[k]
    # A scalar direction applies to every sort key. Never collapse mixed orders.
    flags = params.get("ascending")
    keys = params.get("sort_cols")
    if (card.get("name") == "sort_by" and isinstance(keys, list)
            and isinstance(flags, list) and flags and len(keys) == len(flags)
            and all(type(f) is bool and f is flags[0] for f in flags)):
        params["ascending"] = flags[0]
    return inputs, params


def run_arm(selector, model, pools, goal, schema, context, folder, local=None, steps=None, *,
            runtime_artifacts=None, published=None, direct_dsl=False, statistics=False,
            statistical_assessment=False, persist_observed_tables=True, input_references=None,
            selection_only=False, require_connected_result=False, terminal_step_bindings=None,
            max_script_nodes=None, binding_failure_feedback=None, semantics=None, freeze_task_id=None,
            observed_statistics=True, statistical_knowledge=True):
    from flowagent.core.table_summary import input_context, input_snapshot, output_summaries, predicted_port_summaries
    from flowagent.core.execution.scheduler import observe_step
    from flowagent.core.semantics.selective_observation import ObservationDeferred
    artifacts = (semantics.observer.tables if semantics is not None and runtime_artifacts is not None
                 else dict(runtime_artifacts or {}))
    from lark.exceptions import LarkError
    from flowagent.core.dsl.validation import validate_dsl
    from flowagent.core.dsl.grammar_specialization import validate_program, generate_dsl_statement

    if not steps:
        raise ValueError('Model-generated capability steps are required')
    if selection_only and (direct_dsl or not statistics or not statistical_assessment
                           or len(steps) != 1 or not steps[0].get("statistical_task")):
        raise ValueError("StatQA selection-only requires one statistical capability step")
    selector._selection_reasons = {}
    selector._local_grammars = {step["step_id"]: local for step in steps} if local else {}
    folder.mkdir(parents=True, exist_ok=True)
    selected, nodes, statements = [], [], []
    before = model.usage_snapshot()
    started = time.perf_counter()
    report = {"status": "failed", "steps": selected, "selection_scope": "subflow" if local else "none",
              "generation_mode": "llm_dsl" if direct_dsl else "json_compile",
              "state_mode": "observed" if runtime_artifacts is not None else "predicted"}
    aliases = {v: k for k, v in (input_references or {"df": "contract.table"}).items()}
    if semantics:
        if not terminal_step_bindings:
            semantics.set_candidate_pools({
                sid: [n for n in pool if local is None or n in local["selection"]["operators"]]
                for sid, pool in pools.items()})
        report["semantics"] = semantics.trace
        report["state_mode"] = semantics.policy
    try:
        for step in steps:
            sid = step["step_id"]
            report.update(failed_stage="selection", failed_step=sid)
            names = [name for name in pools[sid] if local is None or name in local["selection"]["operators"]]
            if not names:
                raise ValueError(f"Step {sid}: no candidate remains after specialization")
            snapshot = list(input_snapshot(step, schema, nodes))
            compact = getattr(selector, "compact_binding", False)
            step_local = local
            parse_with = None
            if semantics:
                refs = [item["ref"] for item, _, _ in snapshot]
                names, hints, allowed = semantics.prepare(step, refs, names, goal=goal)
                if not names:
                    raise ValueError(f"Step {sid}: no binding in the current plan")
                # A targeted observation may have replaced a predicted summary.
                snapshot = list(input_snapshot(step, schema, nodes))
                if direct_dsl:
                    from flowagent.core.dsl.grammar_specialization import build_candidate_grammar, specialize_sort
                    structural = build_candidate_grammar(names, selector.all_operators)
                    step_local = specialize_sort(structural, allowed, aliases)
                    if semantics.reselect and allowed:
                        # Parse the proposal structurally; enforce the local grammar on the accepted call.
                        parse_with = structural
            binding = selector._binding_context(step, schema, nodes, snapshot, compact)
            if semantics and hints:
                binding["semantic"] = hints
            binding["subtask_goal"] = goal
            if step.get("intent_groups"):
                binding["intent_groups"] = step["intent_groups"]
            summaries = [summary for _, summary, _ in snapshot if summary is not None]
            profile_start = time.perf_counter()
            context_text = input_context(step, schema, nodes, statistics=statistics and observed_statistics, tables=artifacts,
                                         snapshot=snapshot)
            if statistics and observed_statistics:
                report["statistics_time"] = report.get("statistics_time",0) + time.perf_counter()-profile_start
            knowledge = ""
            if statistics and statistical_knowledge and step.get("statistical_task"):
                from flowagent.core.table_statistics import get_statistical_knowledge
                knowledge = get_statistical_knowledge(step["statistical_task"])
            if knowledge:
                context_text += "\n\nStatistical Knowledge:\n" + knowledge
            binding_text = json.dumps(binding, ensure_ascii=False)
            report.setdefault("step_inputs", {})[str(sid)] = {
                "input_sources": {item["ref"]: "observed" if observed else "predicted"
                                  for item, _, observed in snapshot},
                "summaries": summaries, "serialized_summary": context_text,
                "binding_text": binding_text, "candidates": names,
                **({"statistical_task": step.get("statistical_task"), "statistical_knowledge": knowledge} if statistics else {}),
            }
            if freeze_task_id is not None:
                # Capture before either generator sees this step. Never mine a completed review.
                from experiments.pilots.semantic_frozen import freeze_decision, generation_settings
                snapshot = freeze_decision(freeze_task_id, semantics, goal, steps, step, schema,
                                           names, binding, context_text, aliases, selector.all_operators)
                report.setdefault("freeze", {})[sid] = snapshot["status"]
                if snapshot["status"] == "ready":
                    snapshot["generation_settings"] = generation_settings(model)
                    (folder / "frozen").mkdir(exist_ok=True)
                    write_json(folder / "frozen" / f"step_{sid}.json", snapshot)
            if direct_dsl:
                if step_local is None:
                    raise ValueError("Direct DSL generation requires Ghat")
                raw_file = folder / f"step_{sid}.raw.flowdsl"
                raw, name, params, inputs = generate_dsl_statement(
                    model, step_local, step, names, selector.all_operators, context_text, binding, raw_file,
                    aliases=aliases if semantics else None, parse_with=parse_with)
                statements.append(raw)
                reason = {}
            else:
                # Only request the existing soft prediction for an entirely opaque
                # pool whose output has a consumer. Keep the Direct-P control intact.
                need_hint = (semantics is not None and semantics.mode!="off" and semantics.inference is None and runtime_artifacts is None
                             and all(semantics.contracts[n].effect is None for n in names)
                             and any(sid in child.get("dependencies", []) for child in steps))
                name, params = selector._select_best_op_with_llm(sid, step["intent"], step["category"],
                                                                names, context_text, binding_text,
                                                                **({"statistical_assessment": True, "statistical_task": step.get("statistical_task")} if statistical_assessment else {}),
                                                                **({"predict_schema": True} if runtime_artifacts is None and (semantics is None or need_hint) else {}))
                reason = selector._selection_reasons.get(str(sid), {})
                if selection_only:
                    assessment = reason.get("statistical_applicability")
                    selected.append({"step_id": sid, "operator": name, "parameters": params,
                                     "inputs": reason.get("input_bindings", {}),
                                     "statistical_applicability": assessment})
                    if not isinstance(assessment, dict) or any(
                        not isinstance(assessment.get(key), list)
                        or not all(isinstance(value, str) for value in assessment[key])
                        for key in ("columns", "applicable_methods")
                    ):
                        raise ValueError("Missing or malformed statistical selection")
                    report["prediction"] = {"columns": assessment["columns"],
                                            "methods": assessment["applicable_methods"]}
                    report["status"] = "selected"
                    report.pop("failed_stage")
                    report.pop("failed_step")
                    return report
                if not name:
                    if statistical_assessment:
                        report["statistical_applicability"] = reason.get("statistical_applicability")
                    raise ValueError(f"Step {sid}: no valid selection: {reason.get('no_match_reason', '')}")
                inputs = reason.get("input_bindings", {})
            card = selector.all_operators[name]["card"]
            if not direct_dsl and semantics:
                normalized = normalize_json_binding(card, inputs, params)
                if normalized != (inputs, params):
                    report.setdefault("normalized_bindings", {})[sid] = {"inputs": inputs, "parameters": params}
                    inputs, params = normalized
            if not direct_dsl and hasattr(semantics,"recovery"):
                def retry(issue):
                    revised = dict(binding, local_replan=issue+" Preserve method, population and filters. Choose one equivalent operation or abstain.")
                    alt, new_params = selector._select_best_op_with_llm(
                        sid,step["intent"],step["category"],names,context_text,json.dumps(revised,ensure_ascii=False))
                    if alt not in names:
                        return None,{},{}
                    new_inputs = selector._selection_reasons[str(sid)].get("input_bindings",{})
                    new_inputs,new_params = normalize_json_binding(selector.all_operators[alt]["card"],new_inputs,new_params)
                    return alt,new_params,new_inputs

                name,params,inputs,reused=semantics.recovery.attempt(
                    semantics,sid,name,params,inputs,refs,step is steps[-1] and not terminal_step_bindings
                    and bool(nodes) and inputs.get("df")==f'step_{nodes[-1]["step_id"]}.out_1',retry,model)
                if reused:
                    steps=steps[:-1]
                    break
                card=selector.all_operators[name]["card"]
                reason=selector._selection_reasons.get(str(sid),reason)
            selected.append({
                "step_id": sid,
                **({"intent_groups": step["intent_groups"]} if step.get("intent_groups") else {}),
                "operator": name,
                "parameters": params,
                "inputs": inputs,
                "selection_reason": reason.get("reason", ""),
                "parameter_reason": reason.get("parameter_reason", {}),
                **({"statistical_applicability": reason.get("statistical_applicability")} if statistical_assessment else {}),
                **({"raw_dsl_file": raw_file.name} if direct_dsl else {}),
            })
            if max_script_nodes is not None and sum(item["operator"] == "script" for item in selected) > max_script_nodes:
                raise ValueError("Workflow exceeds the official Script node limit")
            # Declared dependencies must be consumed, including collection-valued ports.
            refs = [ref for value in inputs.values() for ref in (value if isinstance(value, list) else [value])]
            missing_deps = [dep for dep in step.get("dependencies", [])
                            if not any(isinstance(ref, str) and ref.startswith(f"step_{dep}.")
                                       for ref in refs)]
            if require_connected_result and missing_deps:
                raise ValueError(f"Step {sid}: selected bindings omit declared dependencies {missing_deps}")
            node = {"step_id": sid, "operator_card": card,
                    "operator_name": name, "suggested_params": params, "input_bindings": inputs}
            if semantics:
                report["failed_stage"] = "semantic_binding"
                from flowagent.core.semantics.composition import SemanticConflict
                try:
                    predicted_state = semantics.check(node)
                except SemanticConflict:
                    updated = semantics.reselect_sort(
                        node, lambda choices, info: choose_sort(model, goal, context_text, choices, info))
                    if updated is None:
                        raise
                    node["suggested_params"] = params = updated
                    predicted_state = semantics.check(node)
                    selected[-1]["parameters"] = params
                    if direct_dsl:
                        ref = aliases.get(inputs["df"], inputs["df"])
                        args = ", ".join(f"{key}={json.dumps(value, ensure_ascii=False)}"
                                         for key, value in params.items())
                        statements[-1] = f"step_{sid} = op sort(df={ref}, {args})"
                        (folder / f"step_{sid}.revised.flowdsl").write_text(statements[-1], encoding="utf-8")
                if direct_dsl and semantics.reselect and name == "sort":
                    from flowagent.core.dsl.grammar_specialization import parse_generated_statement
                    revision = semantics.trace["steps"][sid].get("revision")
                    try:
                        parse_generated_statement(step_local, statements[-1], sid, names,
                                                  {aliases.get(ref, ref) for ref in refs})
                    except Exception:
                        if revision and "recheck" in revision:
                            revision["recheck"].update(grammar="failed", accepted=False)
                            revision["outcome"] = "recheck_failed"
                        raise
                    if revision and "recheck" in revision:
                        revision["recheck"]["grammar"] = "passed"
            if semantics and runtime_artifacts is None:
                hint = reason.get("predicted_output_schema") if reason.get("parameters") == params else None
                consumer = any(sid in child.get("dependencies", []) for child in steps)
                semantics.commit(node, predicted_state, schema_hint=hint,
                                 infer_for_consumer=not compact or consumer)
                report["prediction_protocol"] = "shared_operator_effects"
                report.setdefault("predicted_summaries", {})[str(sid)] = node["table_summaries"]
            elif runtime_artifacts is None:
                report["failed_stage"] = "state_prediction"
                if direct_dsl:
                    # Historical BNF-P direct statement protocol returns only DSL.
                    # Keep its existing schema path until a separate protocol revision.
                    actual_step = {**step, "produced_fields": []}
                    source = step.get("source_name") or next(iter(step.get("input_artifacts", [])), None) or next(iter(schema))
                    state = selector._build_input_artifact_state(step["dependencies"], nodes, schema, source_name=source)
                    predicted = selector._propagate_artifact_state(actual_step, state, name, params, card).to_dict()
                    node["output_artifact_state"] = predicted
                    node["table_summaries"] = output_summaries(node, step, schema, nodes)
                    report["prediction_protocol"] = "historical_bnf_card_parameter_rules"
                else:
                    # Direct-P: same selection response supplies schema; no per-operator branches.
                    node["table_summaries"] = predicted_port_summaries(node, reason.get("predicted_output_schema"))
                    fields = list(dict.fromkeys(c["name"] for summary in node["table_summaries"].values()
                                               for c in summary["columns"]))
                    predicted = {"name": f"step_{sid}", "available_fields": fields, "dtypes": {},
                                 "state_source": "predicted", "observation_scope": "card_source_and_parameters"}
                    node["output_artifact_state"] = predicted
                    report["prediction_protocol"] = "same_selection_card_source"
                    selected[-1]["predicted_output_schema"] = reason.get("predicted_output_schema")
                node["summary_observed"] = False
                report.setdefault("predicted_schemas", {})[str(sid)] = predicted
                report.setdefault("predicted_summaries", {})[str(sid)] = node["table_summaries"]
            else:
                # Direct-O/BNF-O: only successful real execution establishes output state.
                report["failed_stage"] = "execution"
                observe_started = time.perf_counter()
                try:
                    try:
                        outputs = observe_step(selector.all_operators, node, artifacts)
                    except Exception as exc:
                        feedback = (binding_failure_feedback(exc) if binding_failure_feedback
                                    and not direct_dsl and semantics is None and "binding_recovery" not in report else None)
                        if feedback is None:
                            raise
                        original = selected[-1]
                        ports = reason.get("result_ports", {})
                        recovery = {"step_id": sid, "original": dict(original), "error": feedback,
                                    "status": "rejected"}
                        report["binding_recovery"] = recovery
                        proposal = rebind_observed_parameters(
                            model, step["intent"], context_text, card,
                            {"operator": name, "inputs": inputs, "result_ports": ports, "parameters": params},
                            feedback)
                        recovery["proposal"] = proposal
                        if proposal is None or proposal["suggested_params"] == params:
                            raise
                        new_params = proposal["suggested_params"]
                        node["suggested_params"] = new_params
                        selected[-1] = {**original, "parameters": new_params,
                                        "parameter_reason": proposal["parameter_reason"]}
                        if semantics:
                            predicted_state = semantics.check(node)
                        recovery["status"] = "execution_failed"
                        outputs = observe_step(selector.all_operators, node, artifacts)
                        recovery["status"] = "executed"
                finally:
                    report.setdefault("observed_execution_seconds", {})[str(sid)] = time.perf_counter() - observe_started
                if semantics:
                    semantics.commit(node, predicted_state, outputs)
                report.setdefault("observed_summaries", {})[str(sid)] = node["table_summaries"]
                report.setdefault("observed_schemas", {})[str(sid)] = node["output_artifact_state"]
                # Planned names are not ground truth: log differences without rewriting or rejecting results.
                if node["table_summaries"]:
                    actual = node["output_artifact_state"]["available_fields"]
                    missing = [field for field in step.get("produced_fields", []) if field not in actual]
                    report.setdefault("observed_field_differences", {})[str(sid)] = {
                        "planned_fields": step.get("produced_fields", []),
                        "observed_fields": actual, "missing_planned_fields": missing,
                    }
                if persist_observed_tables:
                    import pandas as pd
                    for out_port, value in outputs.items():
                        if isinstance(value, pd.DataFrame):
                            value.to_parquet(folder / f"step_{sid}_{out_port}.parquet", index=True)
            nodes.append(node)

        report["failed_stage"] = "compilation"
        ports = [p["portId"] for p in nodes[-1]["operator_card"]["returns"]["output_ports"]]
        declared = selector._selection_reasons.get(str(steps[-1]["step_id"]), {}).get("result_ports", {}).get("result")
        port = declared or (ports[0] if len(ports) == 1 else None)
        if port not in ports:
            raise ValueError("Final result port not bound")
        terminal_outputs = {'result': f'step_{steps[-1]["step_id"]}.{port}'}
        if terminal_step_bindings is not None:
            terminal_outputs = {}
            for output_name, sid in terminal_step_bindings.items():
                node = next(n for n in nodes if n["step_id"] == sid)
                ports_for_node = [p["portId"] for p in node["operator_card"]["returns"]["output_ports"]]
                declared = selector._selection_reasons.get(str(sid), {}).get("result_ports", {}).get(output_name)
                bound = declared or (ports_for_node[0] if len(ports_for_node) == 1 else None)
                if bound not in ports_for_node:
                    raise ValueError(f"Output {output_name} is not bound to a valid port")
                terminal_outputs[output_name] = f"step_{sid}.{bound}"
            # A source reloaded explicitly by Input need not consume its initial preview.
            used = {ref for item in selected for value in item.get("inputs", {}).values()
                    for ref in (value if isinstance(value, list) else [value]) if isinstance(ref, str)}
            input_references = {alias: ref for alias, ref in (input_references or {}).items() if ref in used}
            report["terminal_outputs"] = terminal_outputs
        elif not direct_dsl and not require_connected_result:
            consumed = {ref for item in selected for value in item.get('inputs', {}).values()
                        for ref in (value if isinstance(value, list) else [value]) if isinstance(ref, str)}
            for node in nodes[:-1]:
                sid = node['step_id']
                ports_for_node = [item['portId'] for item in node['operator_card']['returns']['output_ports']]
                if not any(f'step_{sid}.{candidate}' in consumed for candidate in ports_for_node):
                    for candidate in ports_for_node:
                        terminal_outputs[f'step_{sid}_{candidate}'] = f'step_{sid}.{candidate}'
        code = (assemble_generated_flow(statements, steps[-1]["step_id"], port, input_references if semantics else None, terminal_outputs)
                if direct_dsl else compile_flow(selected, port, terminal_outputs, input_references))
        (folder / "workflow.flowdsl").write_text(code, encoding="utf-8")
        report["dsl_file"] = "workflow.flowdsl"
        refs = {"df": "contract.table"} if input_references is None else input_references
        report["static"] = validate_dsl(
            code, selector.all_operators, input_contract={ref.split(".", 1)[1] for ref in refs.values()},
            input_columns={ref[9:]: list(table.columns) for ref, table in (runtime_artifacts or {}).items()
                           if ref.startswith("contract.") and hasattr(table, "columns")})
        if local:
            try:
                validate_program(local, code)
                report["specialized_program"] = "pass"
            except (ValueError, TypeError, KeyError, LarkError) as exc:
                report["specialized_program"] = "failed"
                report["specialized_error"] = str(exc)
                if direct_dsl:
                    raise
        if (direct_dsl or semantics is not None) and report["static"]["status"] != "pass":
            raise ValueError(report["static"]["message"])
        if semantics:
            report["terminal_outputs"] = terminal_outputs
        if runtime_artifacts is not None and published is not None:
            report["terminal_outputs"] = terminal_outputs
            for name, reference in terminal_outputs.items():
                published[name] = artifacts[reference]
        report["status"] = "generated"
        report.pop("failed_stage")
        report.pop("failed_step")
    except ObservationDeferred as exc:
        # Keep the proposal for diagnosis, separate from the committed workflow.
        report.update(status="deferred", pending_step=report.pop("failed_step"),
                      pending_call=selected.pop(), error=str(exc))
        report.pop("failed_stage")
    except Exception as exc:
        report["error"] = str(exc)
        if isinstance(getattr(exc, "detail", None), dict):
            report["binding_error"] = exc.detail
            report["failed_stage"] = "field_validation"
        elif getattr(exc, "error_code", None):
            report["operator_error"] = {"code": exc.error_code, "cause": repr(getattr(exc, "cause", None))}
    finally:
        selector._local_grammars = {}
        after = model.usage_snapshot()
        report["usage"] = {key: after[key] - before.get(key, 0) for key in after}
        report["elapsed_seconds"] = time.perf_counter() - started
        write_json(folder / "review.json", report)
    return report


def main():
    from lark.exceptions import LarkError
    from flowagent.core.dsl.grammar_specialization import build_candidate_grammar, predict_local_grammar
    from flowagent.core.operator_retrieval.operator_selector import OperatorSelector
    from flowagent.core.task_planning.category_planner import CategoryPlanner
    from flowagent.library.library_loader_local import load_active_registry, _build_card, load_library
    from flowagent.utils.llm_caller import ModelClient

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--registry", type=Path, default=REGISTRY)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--retrieval-only", action="store_true", help="Record planning and retrieval without DSL generation")
    args = parser.parse_args()
    run_id = "grammar_pilot_" + uuid4().hex[:12]
    folder = args.output or ROOT / "results/pilots" / run_id
    folder.mkdir(parents=True, exist_ok=False)
    task, goal, schema, context = read_case(args.data)
    registry = load_active_registry(args.registry)
    _, _, loaded = load_library(args.registry)
    cards = {name: {"card": _build_card(name, spec), "source_code": loaded.get(name, {}).get("source_code", "")}
             for name, spec in registry["operators"].items() if spec.get("expose", True)}
    from flowagent.utils.model_evidence import EVIDENCE_DIR
    EVIDENCE_DIR.set(folder)
    model = ModelClient()
    run_started = time.perf_counter()
    planner = CategoryPlanner(model)
    capabilities = planner.plan_capabilities(goal, schema, context,
                                           sorted({item["card"]["category"] for item in cards.values()}),
                                           operator_catalog=cards)
    steps = planner.selection_steps(capabilities)
    recall_started = time.perf_counter()
    selector = OperatorSelector(cards, model, retrieval_mode="card_similarity")
    pools = recall_once(selector, steps)
    recall_elapsed = time.perf_counter() - recall_started
    recall_usage = model.usage_snapshot()
    write_json(folder / "input.json", {"task": task, "subflow_goal": goal, "schema": schema, "steps": steps,
                                      "pools": pools, "registry": str(args.registry), "planning_attempt": planner.last_attempt})
    write_json(folder / "retrieval.json", retrieval_diagnostics(selector, pools, steps))
    if args.retrieval_only:
        write_json(folder / "retrieval_run.json", {"recall_elapsed_seconds": recall_elapsed,
                                                    "usage": recall_usage})
        print(f"Retrieval diagnostic saved to {folder}")
        return 0
    direct = run_arm(selector, model, pools, goal, schema, context, folder / "direct", steps=steps)
    before = model.usage_snapshot()
    grammar_folder = folder / "grammar"
    grammar_started = time.perf_counter()
    try:
        names = list(dict.fromkeys(name for values in pools.values() for name in values))
        candidate = build_candidate_grammar(names, selector.all_operators)
        local = predict_local_grammar(candidate, goal,
                                      context + "\nCapability steps and per-step candidates:\n" +
                                      json.dumps([{**s, "candidates": pools[s["step_id"]]} for s in steps], ensure_ascii=False),
                                      model, grammar_folder)
        after = model.usage_snapshot()
        grammar_elapsed = time.perf_counter() - grammar_started
        specialized = run_arm(selector, model, pools, goal, schema, context, folder / "specialized", local, steps=steps)
        specialized["grammar_usage"] = {key: after[key] - before.get(key, 0) for key in after}
        specialized["local_operators"] = local["selection"]["operators"]
        specialized["grammar_elapsed_seconds"] = grammar_elapsed
    except (ValueError, TypeError, KeyError, LarkError) as exc:
        after = model.usage_snapshot()
        specialized = {"status": "failed", "error": str(exc),
                       "grammar_usage": {key: after[key] - before.get(key, 0) for key in after},
                       "grammar_elapsed_seconds": time.perf_counter() - grammar_started}
    specialized["grammar_directory"] = str(grammar_folder)
    write_json(folder / "comparison.json", {"direct": direct, "specialized": specialized,
                                            "recall_elapsed_seconds": recall_elapsed, "recall_usage": recall_usage,
                                            "total_elapsed_seconds": time.perf_counter() - run_started,
                                            "total_model_usage": model.usage_snapshot()})
    print(f"DSL-only comparison saved to {folder}")
    return 0 if direct["status"] == specialized["status"] == "generated" else 1


if __name__ == "__main__":
    raise SystemExit(main())
