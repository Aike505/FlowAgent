"""Deterministic pre-binding questions. Hints are hypotheses, never constraints."""
from dataclasses import asdict

from .information_need import InformationNeed
from .selective_observation import column_decision


def _labels(value):
    if isinstance(value, str):
        return [value] if value else []
    if isinstance(value, list) and all(isinstance(k, str) and k for k in value):
        return list(dict.fromkeys(value))
    return []


def questions(contracts, names, refs, states, role, required, bindings):
    needs, audit = [], []
    refs = list(dict.fromkeys(refs))

    def ask(name, port, parameter, ref, labels, reason):
        for target in labels or [None]:
            needs.append(InformationNeed(
                operator=name, port=port, parameter=parameter, ref=ref,
                property="field_exists" if target is not None else "column_domain",
                target=target, impact=reason))

    if not isinstance(bindings, dict):
        raise ValueError("candidate_bindings must map operator names to partial bindings")
    for name in names:
        contract = contracts[name]
        rules = contract.column_reads
        if rules is None:
            # Only this candidate may invoke the legacy heuristic. Never assign
            # an unscoped question to an arbitrary side of a multi-input call.
            fallback = {}
            if len(contract.required_ports) == 1:
                for ref in refs:
                    state = states[ref]
                    missing = [k for k in required if k not in state.fields]
                    reason = None if state.complete else column_decision(
                        role, [name], required, missing, "decision")
                    fallback[ref] = reason
                    if reason:
                        ask(name, contract.required_ports[0], None, ref, missing, "decision:" + reason)
            source = "decision_fallback" if len(contract.required_ports) == 1 else "unscoped"
            audit.append(dict(operator=name, status="unknown", source=source,
                              reasons=fallback, version=contract.card_version))
            continue

        hint = bindings.get(name, {})
        if not isinstance(hint, dict) or set(hint) - {"inputs", "parameters"}:
            raise ValueError(f"{name}: expected inputs and/or parameters")
        inputs, params = hint.get("inputs", {}), hint.get("parameters", {})
        if not isinstance(inputs, dict) or not isinstance(params, dict):
            raise ValueError(f"{name}: inputs and parameters must be mappings")
        column_count = sum(r.property == "column" for r in rules)
        for rule in rules:
            record = dict(operator=name, source="contract", version=contract.card_version, **asdict(rule))
            audit.append(record)
            if rule.property == "none":
                record["status"] = "no_read"
                continue
            key, port = rule.parameter, rule.port
            if rule.activation == "if_bound":
                if key in params and params[key] is None:
                    record["status"] = "omitted"
                    continue
                if not _labels(params.get(key)):
                    record["status"] = "activation_unknown"
                    continue
            if port in inputs:
                targets = [inputs[port]] if inputs[port] in refs else []
            elif contract.required_ports == (port,):
                targets = refs
            else:
                targets = []
            if not targets:
                record["status"] = "unresolved_port"
                continue
            # A step-level list cannot identify which of several keys it describes.
            labels = _labels(params.get(key))
            origin = "parameter" if labels else "open_choice"
            if key not in params and column_count == 1:
                labels = _labels(required)
                if labels:
                    origin = "step_hint"
            record.update(status="active", refs=targets, labels=labels, origin=origin)
            for ref in targets:
                ask(name, port, key, ref, labels, "contract:" + origin)
    return needs, audit


def resolve_contract(session, entry, step, refs, names, required):
    def snapshot():
        return {r: {**session.states[r].summary(), "flat": session.states[r].flat,
                    "cached": r in session.observer.tables} for r in refs}

    needs, audit = questions(session.contracts, names, refs, session.states, entry["reads"]["role"],
                             required, step.get("candidate_bindings", {}))
    observer = session.observer
    entry.update(column_reads=audit, before=snapshot(), budget_before=observer.budget,
                 candidate_bindings=step.get("candidate_bindings", {}))
    decisions = observer.resolve(needs, session.states, session.nodes, None, session._observe)
    remaining = entry["budget_before"]
    for item in decisions:
        item["budget_before"] = remaining
        remaining -= item["early_executions"]
        item["budget_after"] = remaining
        item["trigger"] = bool(item["early_executions"])
    entry.update(observation_decisions=decisions, after=snapshot(), budget_after=observer.budget)


def record_uses(entry, node, params):
    """Binding overlap, not a causal claim about what changed the proposal."""
    for item in entry.get("observation_decisions", []):
        for use in item["uses"]:
            bound = node["input_bindings"].get(use["port"])
            selected = (node["operator_name"] == use["operator"]
                        and item["ref"] in (bound if isinstance(bound, list) else [bound]))
            if selected and use["parameter"] is None:
                use["used"] = None  # fallback has no parameter-level evidence
                continue
            labels = _labels(params.get(use["parameter"]))
            use["binding_matches"] = selected and bool(labels) and (
                item["target"] is None or item["target"] in labels)
            use["used"] = use["binding_matches"] and item["evidence"] is not None
