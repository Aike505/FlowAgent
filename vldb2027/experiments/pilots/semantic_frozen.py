"""Freeze one pre-selection sort decision and compare local bindings without replanning."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

from flowagent.core.dsl.grammar_specialization import (
    build_candidate_grammar, parse_generated_statement, specialize_sort,
)
from flowagent.core.semantics.binding_domain import Binding, binding_domain, ranking_evidence, repair_options
from flowagent.core.semantics.forward_propagation import directions
from flowagent.utils.operator_utils import format_operator_signatures

# E2 reuses the two Direct endpoints from E1. Run "all" once for the union.
E1 = [(gen, variant) for gen in ("direct", "bnf") for variant in ("structure", "guide")]
E2 = [("direct", variant) for variant in ("structure", "history", "forward", "facts", "guide")]
BLOCKS = {"e1": E1, "e2": E2, "all": list(dict.fromkeys(E1 + E2)),
          "representation": [(g, v) for g in ("direct", "bnf") for v in ("facts", "guide")],
          "recovery": [("direct", "facts")]}


def generation_settings(model):
    config = model.llm_conf
    return {"model": config.model, "temperature": config.temperature, "enable_thinking": config.enable_thinking}


def freeze_decision(task_id, session, question, steps, step, schema, names, binding, context, aliases, operators):
    """Only the tentative plan and committed prefix are available at this point."""
    from flowagent.core.task_planning.category_planner import CAPABILITY_FIELDS

    sid = step["step_id"]
    if session.roles.get(sid) != "order":
        return {"status": "not_planned_order"}
    if "sort" not in names:
        return {"status": "sort_not_recalled"}
    refs = [a["ref"] for a in binding["available_artifacts"]]
    # The pilot requires all declared dependencies. A single df cannot consume two.
    if step.get("dependencies") and (len(step["dependencies"]) != 1 or len(refs) != 1):
        return {"status": "nonlocal_dependencies"}
    states = {ref: session.states[ref] for ref in refs}
    if not states or any(not s.complete for s in states.values()):
        return {"status": "unresolved_schema"}
    demand = session.demand_for(sid)
    domain = binding_domain(states, [demand])
    if not domain:
        return {"status": "empty_structure"}
    if len(domain) > 128:
        return {"status": "wide_domain"}
    # Keep only whitelisted prefix facts. No chosen action, future result, scoring
    # metadata or model response is part of the record.
    return {
        "status": "ready", "task_id": task_id, "step_id": sid, "question": question,
        "plan": [{k: s[k] for k in CAPABILITY_FIELDS if k in s} for s in steps],
        "roles": session.roles, "pool": names, "sort_card": operators["sort"]["card"],
        "source_schema": {n: {"columns": s["columns"], "column_comments": s.get("column_comments", {})}
                          for n, s in schema.items()},
        "context": context, "aliases": {r: aliases.get(r, r) for r in refs},
        "states": {r: asdict(s) for r, s in states.items()},
        "prefix": [{"step_id": n["step_id"], "operator": n["operator_name"],
                    "inputs": n["input_bindings"], "parameters": n["suggested_params"]}
                   for n in session.nodes.values()],
        "demand": asdict(demand) if demand else None,
        "b2": [asdict(b) for b in domain],
        "decisions": [asdict(d) for d in domain.values()],
        "evidence_by_binding": [ranking_evidence(b, states[b.ref], demand) for b in domain],
    }


def domains(record):
    """B3 is a subset in original B2 order. Unknown tuples stay eligible."""
    b2 = [Binding(**b) for b in record["b2"]]
    b3 = [b for b, d in zip(b2, record["decisions"], strict=True) if d["status"] != "conflict"]
    return b2, b3


def evidence(record, variant, options):
    """Both generators receive identical task evidence and visible port names."""
    aliases = record["aliases"]
    common = {k: record[k] for k in ("question", "plan", "roles", "step_id", "pool", "source_schema", "context")}
    common["ports"] = aliases
    common["schema"] = {r: {c: f["dtype"] for c, f in state["fields"].items()}
                        for r, state in record["states"].items()}
    common["signature"] = format_operator_signatures({"sort": {"card": record["sort_card"]}})
    common["allowed"] = [{**asdict(b), "ref": aliases[b.ref]} for b in options]
    if variant != "structure":
        common["history"] = record["prefix"]
    if variant in ("forward", "facts", "guide"):
        common["forward"] = record["states"]
    if variant in ("facts", "guide"):
        common["demand"] = record["demand"]
    return common


def local_prompt(record, generator, variant, options):
    """Hold sort fixed and ask for a single key. Secondary keys are outside this experiment."""
    sid = record["step_id"]
    shared = evidence(record, variant, options)
    prompt = ("Bind the current sort with exactly one key and one direction. Use an input alias "
              "and an allowed tuple. Return only the requested call, without explanations.\n"
              + json.dumps(shared, ensure_ascii=False) + "\n")
    if generator == "direct":
        return prompt + 'Return JSON with df (alias), by (one string) and ascending (one boolean), both parameters in lists.', None
    local = specialize_sort(build_candidate_grammar(["sort"], {"sort": record["sort_card"]}),
                            options, record["aliases"])
    return prompt + f"Return step_{sid} = op sort(...) using this grammar:\n" + local["grammar"], local


def read_binding(record, options, raw, local):
    """Translate JSON and FlowDSL to the same effective tuple; apply the same residual check."""
    refs = {alias: ref for ref, alias in record["aliases"].items()}
    if local is None:
        args = json.loads(raw)
        if not isinstance(args, dict):
            raise ValueError("expected a JSON object")
        alias = args.pop("df")
    else:
        _, args, inputs = parse_generated_statement(local, raw, record["step_id"], ["sort"], refs)
        alias = inputs["df"]
    keys, flags = args.get("by"), args.get("ascending")
    if (set(args) - {"by", "ascending"} or not isinstance(keys, list) or len(keys) != 1
            or not isinstance(keys[0], str) or (flags is not None and (
                not isinstance(flags, list) or not all(type(v) is bool for v in flags)))):
        raise ValueError("expected one sort key and boolean directions")
    chosen = Binding(refs[alias], str(keys[0]), directions(args)[0])
    if chosen not in options:
        raise ValueError("outside frozen joint domain")
    return chosen


def compare_recovery(record, result, b2, b3, decisions, model):
    """Reuse the same first proposal across rejection, local repair and a plain retry."""
    from .grammar_pilot import choose_sort

    first = result["arms"][0]
    chosen = Binding(**first["binding"]) if "binding" in first else None
    conflict = chosen is not None and chosen not in b3
    result["conflict"] = conflict
    if conflict:
        evidence = record["evidence_by_binding"][b2.index(chosen)]
        options = repair_options(chosen, b3, evidence)
        plain = [b for b in b2 if b.ref == chosen.ref and b != chosen]
        result.update(original_evidence=evidence, alternatives=len(options))
    for variant in ("reject", "repair", "retry"):
        arm = {"generation": "direct", "variant": variant, "additional_calls": 0}
        result["arms"].append(arm)
        if not conflict:
            arm["status"] = first["status"]
            if chosen:
                arm["binding"] = asdict(chosen)
            continue
        arm["status"] = "failed"
        if variant == "reject" or not options:
            arm["reason"] = "conflict" if options else "no_replacement"
            continue
        if len(options) == 1 and decisions[options[0]]["status"] == "supported":
            if variant == "repair":
                arm.update(status="deterministic", binding=asdict(options[0]), decision=decisions[options[0]])
            else:
                arm["reason"] = "no_extra_call"
            continue
        choices = options if variant == "repair" else plain
        feedback = {"original": asdict(chosen)}
        if variant == "repair":
            feedback["reasons"] = decisions[chosen]["reasons"]
        before = model.usage_snapshot()
        result["planned_calls"] += 1
        arm["additional_calls"] = 1
        try:
            candidate = choose_sort(model, record["question"], record["context"], choices, feedback)
            if candidate:
                arm["proposal"] = asdict(candidate)
                arm["recheck"] = decisions[candidate]
            if candidate in b3:
                arm.update(status="accepted", binding=asdict(candidate), decision=decisions[candidate])
            else:
                arm["reason"] = "abstained" if candidate is None else "conflict"
        except Exception as exc:
            arm["error"] = str(exc)
        arm["usage"] = {k: v - before.get(k, 0) for k, v in model.usage_snapshot().items()}


def run_matrix(record, block="all", model=None):
    """No model means a dry run. A rejected response is a result, never a reason to replan."""
    if block == "recovery" and "evidence_by_binding" not in record:
        raise ValueError("recovery requires a fresh snapshot with separate key and direction evidence")
    b2, b3 = domains(record)
    decisions = dict(zip(b2, record["decisions"], strict=True))
    result = {"task_id": record["task_id"], "step_id": record["step_id"],
              "b2": record["b2"], "b3": [asdict(b) for b in b3], "decisions": record["decisions"],
              "demand": record["demand"], "arms": [], "planned_calls": 0}
    for gen, variant in BLOCKS[block]:
        options = b3 if variant == "guide" else b2
        arm = {"generation": gen, "variant": variant, "domain": "b3" if variant == "guide" else "b2"}
        result["arms"].append(arm)
        if not options:
            arm["status"] = "empty_domain"
            continue
        if len(options) == 1 and decisions[options[0]]["status"] == "supported":
            arm.update(status="deterministic", binding=asdict(options[0]))
            continue
        result["planned_calls"] += 1
        prompt, local = local_prompt(record, gen, variant, options)
        arm["prompt"] = prompt
        if model is None:
            arm["status"] = "dry_run"
            continue
        before = model.usage_snapshot()
        start = perf_counter()
        try:
            arm["response"] = model.call(prompt)
            chosen = read_binding(record, options, arm["response"], local)
            arm.update(status="accepted", binding=asdict(chosen), decision=decisions[chosen])
        except Exception as exc:
            arm.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        arm["seconds"] = perf_counter() - start
        arm["usage"] = {k: v - before.get(k, 0) for k, v in model.usage_snapshot().items()}
    if block == "recovery":
        compare_recovery(record, result, b2, b3, decisions, model)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path, help="One frozen/step_N.json, never review.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--block", choices=BLOCKS, default="all")
    parser.add_argument("--generate", action="store_true", help="Call the configured model; default only builds prompts")
    args = parser.parse_args()
    record = json.loads(args.snapshot.read_text(encoding="utf8"))
    if record.get("status") != "ready" or "b2" not in record:
        parser.error("expected a ready pre-selection snapshot")
    if args.output.exists():
        parser.error("use a new output file")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    model = None
    if args.generate:
        from dotenv import load_dotenv
        from flowagent.utils.llm_caller import ModelClient
        from flowagent.utils.logger import TASK_ID
        from flowagent.utils.model_evidence import EVIDENCE_DIR
        # Use the same configuration as the PARROT capture process, also in a worktree.
        load_dotenv(Path(__file__).resolve().parents[2] / ".env", override=False)
        TASK_ID.set(record["task_id"])
        EVIDENCE_DIR.set(args.output.parent)
        model = ModelClient(max_retries=0)
        if generation_settings(model) != record.get("generation_settings"):
            parser.error("model or decoding settings differ from the captured run")
    report = run_matrix(record, args.block, model)
    if model is not None:
        report.update(generation_settings=generation_settings(model), usage=model.usage_snapshot())
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(json.dumps({"task": record["task_id"], "step": record["step_id"],
                      "b2": len(report["b2"]), "b3": len(report["b3"]),
                      "planned_calls": report["planned_calls"], "dry_run": model is None}))


if __name__ == "__main__":
    main()
