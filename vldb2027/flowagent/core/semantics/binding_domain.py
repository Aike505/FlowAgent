"""用同一组证据检查 Direct 与 BNF。联合元组避免跨端口、跨列的错误配对。"""

from dataclasses import dataclass
from itertools import product

from .forward_propagation import directions


@dataclass(frozen=True)
class Binding:
    ref: str
    key: str
    ascending: bool


@dataclass(frozen=True)
class Decision:
    status: str
    reasons: tuple[str, ...]
    score: float = 0.0


def check_measure(field, intent):
    """Compare only supported expressions. A different expression is not a proof of inequivalence."""
    if not field.source or not intent.source:
        return Decision("unknown", ("missing source evidence",))
    mismatch = []
    if field.source != intent.source:
        mismatch.append("source")
    if intent.aggregation and field.aggregation != intent.aggregation:
        mismatch.append("aggregation")
    if intent.group and set(field.group) != set(intent.group):
        mismatch.append("group")
    if "source" in mismatch and intent.source_known:
        return Decision("conflict", ("source",), -1)
    if not intent.verified:
        # A grounded outer aggregate and a single direct grouping determine
        # the requested computation. Embedded words describing a source do not.
        direct = (intent.measure_supported and intent.single_goal and intent.direct_group
                  and intent.group_known and len(intent.group) == 1 and intent.aggregation_known
                  and intent.aggregation_evidence and intent.operand_evidence
                  and intent.operand_evidence != intent.measure_evidence)
        if (direct and mismatch == ["aggregation"] and not field.population
                and {intent.aggregation, field.aggregation} <= {"mean", "sum", "min", "max", "count"}):
            return Decision("conflict", ("aggregation",), -1)
        return Decision("unknown", ("unverified mapping", *mismatch), -1 if mismatch else 1)
    if "source" in mismatch:
        return Decision("conflict", tuple(mismatch), -1)
    if mismatch:
        # Restrict hard rejection to distinct named aggregates on the same population.
        distinct = {intent.aggregation, field.aggregation} <= {"mean", "sum", "min", "max", "count"}
        if (distinct and "aggregation" in mismatch and "group" not in mismatch
                and intent.group and not field.population):
            return Decision("conflict", tuple(mismatch), -1)
        return Decision("unknown", tuple(mismatch))
    if field.population:
        return Decision("unknown", ("population needs verification",))
    return Decision("supported", (), 1)


def _direction_status(ascending, demand):
    if not demand or demand.scope_issue or demand.role != "order":
        return "unknown"
    if not (demand.intent.direction_known or demand.intent.verified):
        return "unknown"
    return "supported" if ascending == demand.ascending else "conflict"


def check_order(binding, state, demand):
    if binding.key not in state.fields:
        if state.complete:
            return Decision("conflict", ("missing column",))
        # An unresolved primary key does not invalidate an independent direction requirement.
        if _direction_status(binding.ascending, demand) == "conflict":
            return Decision("conflict", ("direction", "schema unresolved"), -1)
        return Decision("unknown", ("schema unresolved",))
    if not demand or demand.role != "order":
        return Decision("unknown", ("no order requirement",))
    return check_ranking(state.fields[binding.key], binding.ascending, demand)


def check_ranking(field, ascending, demand):
    if demand.scope_issue:
        return Decision("unknown", (demand.scope_issue,))
    intent = demand.intent
    measure = check_measure(field, intent)
    if not (intent.direction_known or intent.verified):
        if measure.status != "conflict":
            return Decision("unknown", ("unverified direction",), measure.score)
    elif ascending != demand.ascending:
        return Decision("conflict", ("direction", *measure.reasons), -1)
    return measure


def _best_alternative(choices):
    # Plans are disjunctive: evidence for one complete alternative is
    # stronger than a merely plausible candidate with the same soft score.
    rank = {"conflict": 0, "unknown": 1, "supported": 2}
    return max(choices, key=lambda d: (rank[d.status], d.score))


def binding_domain(states, demands):
    """Rebuild from the full structural domain when evidence changes. Plans are alternatives."""
    decisions = {}
    for ref, state in states.items():
        for key, asc in product(state.fields, (False, True)):
            b = Binding(ref, key, asc)
            choices = [check_order(b, state, d) for d in demands or (None,)]
            decisions[b] = _best_alternative(choices)
    return decisions


def allowed_bindings(decisions, weight=1.0):
    kept = [b for b, d in decisions.items() if d.status != "conflict"]
    return sorted(kept, key=lambda b: -weight * decisions[b].score)


def ranking_evidence(binding, state, demand):
    """Keep scope, key and direction separate even if one already rules out the call."""
    if not demand or demand.scope_issue or demand.role != "order":
        return {"key": "unknown", "direction": "unknown", "group": "unknown"}
    intent = demand.intent
    field = state.fields.get(binding.key)
    key = check_measure(field, intent).status if field else ("conflict" if state.complete else "unknown")
    direction = _direction_status(binding.ascending, demand)
    group = "unknown"
    if field and field.group and intent.group and (intent.group_known or intent.verified):
        group = "match" if set(field.group) == set(intent.group) else "mismatch"
    return {"key": key, "direction": direction, "group": group}


def repair_options(rejected, allowed, evidence):
    """Never borrow a field from another table or edit an unproven argument."""
    return [b for b in allowed if b.ref == rejected.ref and b != rejected
            and (evidence["key"] == "conflict" or b.key == rejected.key)
            and (evidence["direction"] == "conflict" or b.ascending == rejected.ascending)]


def check_call(name, inputs, params, states, demand, output):
    """Audit the effective primary key, including PARROT's length-mismatch fallback."""
    state = states.get(inputs.get("df")) if isinstance(inputs.get("df"), str) else None
    if name == "sort_by" and state and params.get("sort_cols"):
        keys = params["sort_cols"]
        ascending = params.get("ascending", True)
        if isinstance(keys, list) and isinstance(keys[0], str) and type(ascending) is bool:
            return check_order(Binding(state.ref, keys[0], ascending), state, demand)
    if name == "topk" and demand and demand.role == "head" and state and state.order:
        order = state.order[0]
        return check_ranking(order.field, order.ascending, demand)
    if name == "sort" and state and params.get("by"):
        keys = params["by"]
        if state.complete and not set(keys) <= state.fields.keys():
            return Decision("conflict", ("missing column",))
        return check_order(Binding(state.ref, keys[0], directions(params)[0]), state, demand)
    if name == "groupby" and state and state.complete:
        if not (set(params["by"]) | set(params["agg"])) <= state.fields.keys():
            return Decision("conflict", ("missing aggregation input",))
    if name == "select" and state and state.complete:
        if not set(params["columns"]) <= state.fields.keys():
            return Decision("conflict", ("projection silently drops missing column",))
    if name == "groupby" and demand and demand.role == "aggregate" and output.complete:
        if demand.scope_issue:
            return Decision("unknown", (demand.scope_issue,))
        # A grouping key can itself be the desired ranking measure. Only
        # reject here if every surviving output field conflicts.
        candidates = [check_measure(f, demand.intent) for f in output.fields.values()]
        if candidates:
            return _best_alternative(candidates)
    return Decision("unknown", ("no applicable comparison",))


def label_evidence(state, columns):
    """Absence requires a closed, supported column domain."""
    return {c: "supported" if c in state.fields else
            "conflict" if state.complete and state.flat else "unknown" for c in columns}


def output_evidence(contract, parameters, output, demand):
    """Projection's argument bounds its output even when its input schema is open."""
    if not demand or contract.outputs != ("out_1",):
        return {}
    evidence = label_evidence(output, demand.columns)
    chosen = parameters.get("columns")
    if contract.effect == "projection_v1" and isinstance(chosen, list):
        for column in demand.columns:
            if column not in chosen:
                evidence[column] = "conflict"
    return evidence
