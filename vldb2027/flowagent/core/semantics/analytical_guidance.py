"""Advisory consumer reads and deterministic checks of already bound parameters."""
from .binding_domain import Decision
from .table_state import TerminalState

# Only operators that cannot invent new labels. No semantic inference from label spelling.
INHERIT = {"da_project","da_sort","da_top","subset_v1","da_select_ordered_window",
           "da_normalize_text","da_fill_missing_values","da_normalize_numeric_columns",
           "da_cast_column_types"}
TERMINALS = {"da_answer_list","da_heatmap_visualization","da_difference_between_values"}
# Exact, mandatory reads for effective bindings. Omit permissive alias resolvers.
READ = {
    "select_columns": ("fields",), "sort_by": ("sort_cols",), "top_k": ("sort_col",),
    "select_ordered_window": ("order_col","columns"), "groupby_aggregate": ("group_cols",),
    "derive_numeric_column": ("left_col","right_col"), "partition_measure": ("col","group_cols"),
    "weighted_mean": ("col","weight_col","group_cols"), "extract_pattern": ("field",),
    "sum_columns_rowwise": ("columns",), "parse_date_column": ("column",),
    "quantile_value": ("col",), "missing_value_summary": ("columns",),
    "transform_numeric": ("col",), "flag_outliers": ("col",), "normalize_text": ("columns",),
    "lagged_change": ("col",), "cast_column_types": ("mapping",),
}


def shared_reads(consumers):
    branches = [{k for k in (v.get("reads") or ()) if isinstance(k, str)} for v in consumers]
    return sorted(set.intersection(*branches)) if branches else []


def advise(names, states, contracts, consumers, scores, entry, hints):
    """Use a bounded preference only for present labels. No change to retrieval membership."""
    shared = shared_reads(consumers)
    if not shared:
        return names
    present = {r: [k for k in shared if k in s.fields] for r,s in states.items()}
    entry["advisory_reads"] = {"common":shared, "available":present}
    refs = [r for r, cols in present.items() if cols]
    if not refs:
        return names
    hints["conditional_preservation"] = {
        "if_consumed_unchanged":shared, "possible_sources":present,
        "rule":"Keep these fields for later reads when appropriate. Planned aliases are tentative."}
    # Preserve the retriever order except within a 0.025 cosine margin.
    def merit(name):
        effect = contracts[name].effect
        return scores[name] + (0.025 if effect in INHERIT else -0.025 if effect in TERMINALS else 0)
    if scores and all(n in scores for n in names):
        ordered = list(names)
        for i in range(1, len(ordered)):
            a, b = ordered[i-1:i+1]
            if abs(scores[a]-scores[b]) <= 0.025 and merit(b)-scores[b] > merit(a)-scores[a]:
                ordered[i-1:i+1] = [b,a]
        entry["semantic_scores"] = {n:merit(n) for n in names}
        entry["order_changed"] = ordered != names
        return ordered
    return names


def inspect_inputs(name, inputs, params, states):
    checks = {}
    if name == "join_tables":
        for side in ("left","right"):
            checks[side] = [params.get("on") or params.get(side+"_on")]
    elif name == "independent_ttest":
        checks = {"sample_a":[params.get("col_a")],"sample_b":[params.get("col_b")]}
    elif "df" in inputs:
        checks["df"] = [params.get(k) for k in READ.get(name, ())]
    missing = []
    for port, args in checks.items():
        ref = inputs.get(port)
        state = states.get(ref) if isinstance(ref,str) else None
        if isinstance(state,TerminalState):
            missing.append(port+" requires a table")
        elif state and state.complete and state.flat:
            for arg in args:
                for key in arg if isinstance(arg,(list,dict,tuple)) else [arg]:
                    if isinstance(key,str) and key and key not in state.fields:
                        missing.append(f"{port}.{key}")
    if missing:
        return Decision("conflict", ("absent input",*missing), -1)
    if name == "groupby_aggregate" and params.get("group_cols")==[]:
        return Decision("conflict", ("empty grouping",), -1)
    return None


def scope_match(field, *, population=None, denominator=None, group=None):
    """Compare identities, never assume two filter versions are disjoint."""
    checks = [(field.population,population), (field.denominator,denominator), (field.group,group)]
    requested = [(a,b) for a,b in checks if b is not None]
    if not requested or any(not a or a != b for a,b in requested):
        return Decision("unknown", ("scope not established",))
    return Decision("supported", ("same scope",), 1)
