"""Propose decision-relevant questions before binding. Only the observer can answer them."""

from dataclasses import asdict
from time import perf_counter
from typing import Literal

from pydantic import SkipValidation, ValidationError, model_validator

from .contract_knowledge import Record, ask


class InformationNeed(Record):
    operator: str
    port: str
    parameter: str | None
    ref: str
    property: Literal["field_exists", "column_domain", "dtype", "row_count", "missing_count", "semantic"]
    target: str | None
    impact: str
    condition: str | None = None  # Verbatim user condition, never a computed fact.

    @model_validator(mode="after")
    def check_target(self):
        if (self.target is None) != (self.property in ("column_domain", "row_count")):
            raise ValueError("Target does not match the requested property")
        return self


class Needs(Record):
    # Keep the full item schema in the prompt. Validate records individually below.
    needs: list[SkipValidation[InformationNeed]]


PROMPT = """FlowAgent information needs
Consider plausible partial bindings for this step, given the goal and applicable demand.
If an output_requirement is present, inheriting_candidates can only retain existing
labels. Treat guarded or unverified requirements (necessary=false) as possibilities.
Propose only unresolved questions whose possible answers could change feasibility, an
input or argument choice, or whether to commit. In impact, contrast those consequences.
If several properties matter jointly, link them in their impacts. Prioritize blocking needs.
Use the exact candidate name, its input port and the particular input ref for that port.
Use the affected parameter name or null for a call or input decision. Respect declared
parameter_ports. For a conditional choice that cannot be made without this fact,
set condition to the exact clause in goal requiring it (including the field name
when applicable). A field label alone is not a clause. Otherwise use null. Never quote a plan, hypothesis or card.
Planned fields are step-level hints. Do not require every field on every input.
Facts and observed summaries supply evidence. A partial schema can omit existing fields.
Samples cannot prove global properties. Prior hypotheses and offline preconditions are
fallible. Check a consequential prediction even if it looks plausible.
For field_exists, dtype or missing_count, target the exact field label. Use null for
row_count or column_domain (all column names, only if a specific name cannot suffice).
Use semantic for a meaning that table inspection cannot establish, naming it in target.
Return needs in priority order, or [] under needs if no question matters. Do not propose
commands, answers, complete outputs or checks unrelated to the current decision."""


def _candidate(card, knowledge):
    keys = ("description", "input_ports", "parameter_ports", "constraints", "returns")
    interface = {k: card[k] for k in keys if k in card}
    interface["parameter_schema"] = [
        p for p in card.get("parameter_schema", card.get("parameters", []))
        if isinstance(p, dict) and not p.get("internal")
    ]
    interface["preconditions"] = [rule.model_dump() for rule in knowledge.preconditions]
    return interface


def propose_needs(inference, step, goal, names, operators, states, nodes,
                  demand, *, output_requirement=None) -> tuple[list[InformationNeed], dict]:
    candidates = {n: _candidate(operators[n]["card"], inference.knowledge[n]) for n in names}
    inputs = {ref: inference.evidence(ref, states, nodes) for ref in states}
    keys = ("step_id", "intent", "capability", "candidate_bindings", "required_fields", "produced_fields", "expected_output")
    payload = {"goal": goal, "step": {k: step[k] for k in keys if k in step},
               "candidates": candidates, "inputs": inputs, "demand": asdict(demand) if demand else None}
    if output_requirement:
        payload["output_requirement"] = output_requirement
    model = inference.model
    start, before = perf_counter(), model.usage_snapshot()
    needs, errors = {}, {}
    try:
        reply = ask(model, PROMPT, payload, Needs)
    except (ValueError, TypeError, TimeoutError, ConnectionError) as exc:
        errors["call"] = type(exc).__name__
    else:
        for i, raw in enumerate(reply.needs):
            try:
                need = InformationNeed.model_validate(raw)
            except ValidationError:
                errors[str(i)] = "invalid_need"
                continue
            card = candidates.get(need.operator, {})
            ports = {p["name"] for p in card.get("input_ports", [])}
            parameters = {p["name"] for p in card.get("parameter_schema", [])}
            if (need.ref not in inputs or need.port not in ports
                    or (need.parameter is not None and need.parameter not in parameters)):
                errors[str(i)] = "out_of_scope"
                continue
            owner = card.get("parameter_ports", {}).get(need.parameter)
            if owner is not None and need.port != owner:
                errors[str(i)] = "wrong_parameter_port"
                continue
            if need.condition is not None:
                quote = need.condition.strip()
                target = (need.target or "").casefold()
                if not quote or quote not in goal or target == quote.casefold() or target not in quote.casefold():
                    errors[str(i)] = "unconfirmed_condition"
                    quote = None
                need = need.model_copy(update={"condition": quote})
            key = (need.operator, need.port, need.parameter, need.ref, need.property, need.target)
            if key not in needs or (need.condition and not needs[key].condition):
                needs[key] = need
    usage = {k: v - before.get(k, 0) for k, v in model.usage_snapshot().items() if k in
             ("llm_calls", "input_tokens", "output_tokens", "total_tokens")}
    return list(needs.values()), {"usage": usage, "errors": errors, "seconds": perf_counter() - start}
