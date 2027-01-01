"""Optional pre-commit guidance. Plan hypotheses never constitute hard evidence."""
import re


def demands(steps, outputs, slots):
    result = {}
    for step in reversed(steps):
        sid = step["step_id"]
        children = [t for t in steps if sid in t["dependencies"]]
        direct = [k for k,v in (outputs or {}).items() if v == sid]
        if not outputs and not children:
            direct = list(slots)
        reachable = list(dict.fromkeys(direct + [k for c in children for k in result[c["step_id"]]["slots"]]))
        result[sid] = dict(slots=reachable, direct=direct, children=[c["step_id"] for c in children],
                           reads=sorted({f for c in children if len(c["dependencies"])==1
                                        for f in c.get("required_fields",[]) if isinstance(f,str)}))
    return result


def guide(composition, step, names, hints, states, entry):
    d = composition.flow_demands[step["step_id"]]
    children = composition.consumers.get(step["step_id"], [])
    context = " ".join(c["goal"] for c in children).lower()
    prefer = None
    if "flag_outliers" in names and "detect_outliers_zscore" in names and re.search(
            r"inlier|non.outlier|without outliers|exclude outlier|remove outlier|filter out|all rows|not outlier",context):
        prefer = "flag_outliers"
    if "correlation" in step["intent"].lower() and "correlation_matrix" in names:
        prefer = "hypothesis_test" if "hypothesis_test" in names and "p_value" in d["slots"] else "correlation_matrix"
    if not (children or d["direct"]):
        return names
    facts = {ref:[k for k in d["reads"] if k in state.fields] for ref,state in states.items()}
    request = dict(reachable_answers=d["slots"],preserve_if_needed=facts,
                   branch_evidence={k:composition.requirements[k] for k in d["direct"] if k in composition.requirements})
    if prefer:
        request["conditional_preference"] = prefer
        if prefer=="flag_outliers":
            request["population"] = "Detection outputs only matches. Preserve both populations for complement reads."
    entry["dag_use"] = dict(d, preferred=prefer, reordered=bool(prefer and names[0]!=prefer))
    hints["tentative_dag"] = request
    return [prefer]+[n for n in names if n!=prefer] if prefer else names


def assess(entry, output, name, params):
    d = entry.get("dag_use")
    if not d:
        return
    missing = sorted(set(d["reads"])-set(output.fields))
    status = "not_applicable" if not d["reads"] else "satisfied"
    if missing:
        status = "contradicted" if output.complete else "uncertain"
    d.update(schema=status, missing=missing, hard_exclusion=False)
    if name=="select_columns" and missing:
        d["projection_risk"]=True
    if name=="detect_outliers_zscore" and d["preferred"]=="flag_outliers":
        d["population_risk"]=True
