"""DABench output-first planning. The model sees public slots only."""
import json


def instructions(mode, slots):
    if mode == "B0":
        return ""
    prompt = """
In the single JSON object, write requirements BEFORE steps. requirements is an
object keyed by exactly these public answer IDs: """ + json.dumps(slots) + """
For each value state target_measure, target_population and required_evidence.
Include grain, aggregation, statistical_method, ordering, expected_type, unit,
precision and cardinality only if specified. Keep values short. No guessed data.
Use separate row sets for different denominators. For inlier statistics preserve
ALL rows when flagging before filtering. Detection alone emits only outliers.
Calculate on original samples, never on their summaries unless explicitly asked.
Do not plan extra steps just for formatting, rounding or copying an existing result.
"""
    if mode == "B2":
        prompt += """
Add outputs mapping EACH answer ID to its producing integer step_id.
Steps form a DAG. Use input_artifacts for raw sources and dependencies for
actual consumed results only. Branch from the same source when needed. Retain
each requested output even if also consumed. End each branch once complete.
For a cross-column extremum on one row, retain that one row as evidence.
Never list a dangling step or consume the metrics of a model to train it again.
"""
    return prompt


def validate(mode, slots, payload, steps):
    if mode == "B0":
        return {}, None
    req = payload.get("requirements")
    if not isinstance(req, dict) or set(req) != set(slots) or not all(
            isinstance(v, dict) and v for v in req.values()):
        raise ValueError("Missing output requirements")
    if mode == "B1":
        return req, None
    out = payload.get("outputs")
    if not isinstance(out, dict) or set(out) != set(slots):
        raise ValueError("Missing output binding")
    out = {k: v.get("step_id") if isinstance(v, dict) else v for k,v in out.items()}
    seen = set()
    for s in steps:
        i = s["step_id"]
        if i in seen or not set(s["dependencies"]) <= seen:
            raise ValueError("Invalid topological order")
        seen.add(i)
    if any(type(i) != int or i not in seen for i in out.values()):
        raise ValueError("Invalid producer")
    live = set(out.values())
    for s in reversed(steps):
        if s["step_id"] not in live:
            raise ValueError("Unreachable step")
        live.update(s["dependencies"])
        s["answer_slots"] = [k for k, i in out.items() if i == s["step_id"]]
        s["terminal"] = bool(s["answer_slots"])
    return req, out
