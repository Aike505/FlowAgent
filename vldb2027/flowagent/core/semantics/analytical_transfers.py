"""Conditional facts for the analytical registry. No sampling or operator execution."""
from dataclasses import replace

from .table_state import Field, Ordering, RowLineage, TableState, TerminalState


def _labels(value):
    return [value] if isinstance(value, str) else list(value or [])


def _ids(state, labels):
    return tuple(state.fields[c].identity for c in labels if c in state.fields)


def _join(left, right, p, ref):
    parents = left.ref, right.ref
    result = TableState(ref, {}, False, rows=(ref,), lineage=RowLineage(parents, "match"))
    if not left.complete or not right.complete:
        return result
    keys = [_labels(p.get("on") or p.get(k)) for k in ("left_on", "right_on")]
    suffix = p.get("suffixes") or ["_x", "_y"]
    if not keys[0] or len(keys[0]) != len(keys[1]) or len(suffix) != 2:
        return result
    coalesced = {x for x, y in zip(*keys) if x == y}
    shared = (left.fields.keys() & right.fields.keys()) - coalesced
    fields = {}
    for i, state in enumerate((left, right)):
        for name, f in state.fields.items():
            if name in coalesced and i:
                continue
            label = name + (suffix[i] or "") if name in shared else name
            if label in fields or (name in coalesced and name not in right.fields):
                return result
            origins = (f.identity, right.fields[name].identity) if name in coalesced else (f.identity,)
            fields[label] = Field(f"{ref}.{label}", operands=origins, operation=p.get("how", "inner"),
                                  null_policy="unmatched_nullable" if p.get("how") != "inner" else None)
    return replace(result, fields=fields, complete=True)


def _summary(ref, name, states, labels, operands, *, count=1, complete=True,
             nulls=None, units=None, group=(), operation=None):
    parents = tuple(s.ref for s in states)
    fields = {k: Field(f"{ref}.{k}", aggregation=name, group=group,
                       population=tuple(x for s in states for x in (s.rows or (s.ref,))),
                       operands=operands, null_policy=nulls, operation=operation,
                       unit=(units or {}).get(k)) for k in labels}
    return TableState(ref, fields, complete, grain=group, keys=group, rows=(ref,),
                      lineage=RowLineage(parents, "group"), row_count=count)


def _rewrite(s, ref, changes, subset=False):
    replaced = set(_ids(s, changes))
    fields = {**s.fields, **changes}
    return replace(s, ref=ref, fields=fields, observed=False,
                   order=() if any(o.field.identity in replaced for o in s.order) else s.order,
                   keys=() if replaced.intersection(s.keys) else s.keys,
                   grain=() if replaced.intersection(s.grain) else s.grain,
                   rows=(ref,) if subset else s.rows, row_count=None if subset else s.row_count,
                   lineage=RowLineage((s.ref,), "subset" if subset else "preserve"))


def predict(contract, inputs, p, step, ref):
    name = contract.name
    if name == "difference_between_values":
        sides = [p[k] for k in ("left", "right")]
        operands = tuple(v.fields[c].identity if c in v.fields else v.ref
                         for v, c in zip(sides, (p.get("left_col"), p.get("right_col")))
                         if isinstance(v, (TableState, TerminalState)))
        parents = tuple(v.ref for v in sides if isinstance(v, (TableState, TerminalState)))
        return TerminalState(ref, "str", parents, operands, p.get("unit") or None)
    if name == "join_tables":
        return _join(inputs["left"], inputs["right"], p, ref)
    if name == "independent_ttest":
        a, b = inputs["sample_a"], inputs["sample_b"]
        operands = _ids(a, [p.get("col_a")]) + _ids(b, [p.get("col_b")])
        return _summary(ref, name, (a, b),
                        "test statistic p_value alpha significance n_a n_b equal_var alternative nan_policy".split(),
                        operands, nulls=p.get("nan_policy"))
    s = inputs.get("df")
    if not isinstance(s, TableState) or not s.flat:
        return None
    col, new = p.get("col"), p.get("new_col")
    cols = p.get("columns") or ([col] if col else [])
    if name in ("answer_list", "heatmap_visualization"):
        selected = list(s.fields) if name == "heatmap_visualization" or not col else [col]
        return TerminalState(ref, "list" if name == "answer_list" else "dict", (s.ref,), _ids(s, selected))
    if name == "select_ordered_window":
        key, asc = p.get("order_col"), p.get("ascending", True)
        if key not in s.fields or "__sort_key__" in s.fields or type(asc) is not bool:
            return None
        order = (Ordering(s.fields[key], asc, step, nulls="last"),)
        labels = cols or list(s.fields)
        if len(set(labels)) != len(labels) or not set(labels) <= s.fields.keys():
            return None
        n = min(s.row_count, max(1, int(p["window_size"]))) if s.row_count is not None else None
        return replace(s, ref=ref, observed=False, fields={k:s.fields[k] for k in labels},
                       keys=(), order=order, selected_by=s.selected_by+order, rows=(ref,),
                       lineage=RowLineage((s.ref,), "subset"), row_count=n)

    def derived(label, sources, nulls=None, dtype=None, operation=None):
        return Field(f"{ref}.{label}", operands=_ids(s, sources), operation=operation or name,
                     population=s.rows or (s.ref,), null_policy=nulls, dtype=dtype)

    if name in ("normalize_text", "normalize_numeric_columns", "fill_missing_values", "cast_column_types"):
        mapping = p.get("mapping") or {}
        targets = list(mapping) or cols or list(s.fields)
        if not set(targets) <= s.fields.keys():
            return None
        policy = {"normalize_text":"preserve", "normalize_numeric_columns":"skip",
                  "cast_column_types":p.get("errors"), "fill_missing_values":p.get("strategy")}[name]
        return _rewrite(s, ref, {k:derived(k, [k], policy, mapping.get(k),
                                           name + ":" + str(p.get("method") or policy)) for k in targets})
    if name == "sum_columns_rowwise":
        return _rewrite(s, ref, {new:derived(new, cols, "skip")})
    if name == "parse_date_column":
        k = p.get("into") or p["column"]
        return _rewrite(s, ref, {k:derived(k, [p["column"]], p.get("errors"))})
    if name == "bucketize_numeric_column":
        return _rewrite(s, ref, {new:derived(new, [p["source_col"]], "outside_missing", "category")})
    if name == "extract_pattern":
        k = p["into"]
        drop = p.get("drop_unmatched", False)
        return _rewrite(s, ref, {k:derived(k, [p["field"]], "drop" if drop else "nullable", "object")}, drop)
    if name == "detect_outliers_zscore":
        k = p["zscore_col"]
        return _rewrite(s, ref, {k:derived(k, [col], "drop"),
                                 "is_outlier":derived("is_outlier", [col], "drop", "bool")}, True)
    if name == "numeric_interval_decision":
        return _rewrite(s, ref, {new:derived(new, [col], "mask", "boolean"),
                                 "decision":derived("decision", [col], "mask")})

    def summary(labels, sources=cols, **kw):
        return _summary(ref, name, (s,), labels, _ids(s, sources), **kw)

    if name == "sum_numeric_values":
        return summary([new], cols if len(cols) == 1 else [], nulls="skip")
    if name == "correlation_matrix":
        # Coercion may drop entire axes, including explicitly named inputs.
        return replace(summary([], count=None, complete=False), lineage=RowLineage((s.ref,), "pairwise"))
    if name == "descriptive_stats":
        if not cols:
            return summary([], count=None, complete=False)
        aliases = dict(n_unique="unique_count", num_unique="unique_count", frequency="top_freq",
                       q25="q1", q50="median", q75="q3", **{"25%":"q1","50%":"median","75%":"q3"})
        stats = [str(v).lower() for v in p.get("stats") or ["mean","median","std","min","max"]]
        labels = (["column"] if len(cols)>1 else []) + [aliases.get(v, v) for v in stats] + ["value_type"]
        return summary(labels, count=len(cols), nulls="skip")
    if name == "quantile_value":
        return summary([new], nulls="skip", operation=str(p["quantile"]))
    if name == "distribution_moments":
        return summary("skew kurtosis backend bias fisher nan_policy".split(), nulls=p["nan_policy"])
    if name == "hypothesis_test":
        test = str(p["test"]).lower()
        corr = test in ("pearson","spearman")
        labels = ("test statistic correlation_coefficient p_value relationship_type" if corr else
                  "test statistic p_value significant" if test=="ttest" else "test statistic p_value is_normal")
        return summary(labels.split(), [col, p.get("col2")] if corr or test=="ttest" else [col],
                       nulls="pairwise" if corr else "skip", operation=test)
    if name == "count_within_standard_deviation":
        return summary([new, "column", "mean", "std", "deviations", "ddof", "inclusive"], nulls="skip")
    if name == "simple_regression":
        return summary(["task", "train_rows", "test_rows"], [p.get("target"), *(p.get("features") or [])],
                       complete=False, nulls=p.get("missing_policy"))
    if name == "kruskal_wallis_test":
        mapping = p.get("output_columns") or {}
        return summary([mapping.get(k,k) for k in "test_type statistic p_value decision comment".split()],
                       [p["value_col"], p["group_col"]], nulls="skip")
    if name == "missing_value_summary":
        labels = "column missing_count total_count missing_percentage".split() if cols else []
        return summary(labels, count=len(cols), nulls="blank_or_missing", units={"missing_percentage":"percent"})
    if name == "weighted_mean":
        keys = p.get("group_cols") or []
        if not set(keys) <= s.fields.keys():
            return None
        out = summary(["weighted_mean"], [col,p["weight_col"]], group=_ids(s, keys),
                      count=None if keys else 1, nulls="pairwise_zero_weight_missing")
        grouped = {k:replace(s.fields[k],dtype=None) if s.fields[k].dtype=="object"
                   else s.fields[k] for k in keys}
        return replace(out, fields={**grouped, **out.fields})
    return None
