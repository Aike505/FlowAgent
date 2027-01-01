"""Facts conditional on a successful analytical call. Unhandled shapes stay open."""
from dataclasses import replace

from .table_state import Field, Ordering, RowLineage, TableState


def grouped(state, p, ref):
    keys, agg, aliases = p.get("group_cols"), p.get("agg_dict"), p.get("output_aliases") or {}
    if not (isinstance(keys, list) and keys and isinstance(agg, dict) and isinstance(aliases, dict)
            and all(isinstance(k, str) and k in state.fields for k in keys)):
        return None
    group = tuple(state.fields[k].identity for k in keys)
    # reset_index can infer a new dtype from object-valued grouping keys.
    columns = [(k, replace(state.fields[k],dtype=None) if state.fields[k].dtype=="object"
                else state.fields[k]) for k in keys]
    multiple = any(isinstance(fn, list) for fn in agg.values())
    if not agg:
        columns.append(("count", Field(ref + ".count", aggregation="size", group=group,
                                        population=state.rows, null_policy="include")))
    for col, functions in agg.items():
        old = state.fields.get(col)
        if not old or col in keys:
            return None
        for fn in functions if isinstance(functions, list) else [functions]:
            if not isinstance(fn, str) or fn not in {"sum", "min", "max", "mean", "median", "std", "var", "count", "nunique"}:
                return None
            label = f"{col}_{fn}" if multiple else col
            if not multiple and col not in aliases:
                if fn == "count":
                    label = "count" if len(agg) == 1 else col + "_count"
                elif fn == "nunique":
                    label = "unique_count" if len(agg) == 1 else col + "_unique_count"
            columns.append((label, Field(f"{ref}.{label}", old.source if not old.aggregation else None,
                                         fn, group, state.rows, operand=old.identity, null_policy="skip")))
    labels = [aliases.get(k, k) for k, _ in columns]
    if not all(isinstance(k, str) for k in labels) or len(set(labels)) != len(labels):
        return None
    return TableState(ref, {k: f for k, (_, f) in zip(labels, columns, strict=True)},
                      grain=group, keys=group, rows=(ref,), lineage=RowLineage((state.ref,), "group"))


def transfer(rule, state, p, step, ref):
    if not state.complete or not state.flat:
        return None
    if rule == "da_group":
        return grouped(state, p, ref)
    fields = state.fields.copy()
    changes = {}
    relation = "preserve"
    if rule == "da_project":
        keys = p.get("fields")
        if not (isinstance(keys, list) and keys and all(isinstance(k, str) and k in fields for k in keys)
                and len(set(keys)) == len(keys)):
            return None
        fields = {k: fields[k] for k in keys}
        if not set(state.keys) <= {f.identity for f in fields.values()}:
            changes["keys"] = ()
    elif rule in ("da_sort", "da_top"):
        top = rule == "da_top"
        keys = [p.get("sort_col")] if top else p.get("sort_cols")
        keys = [keys] if isinstance(keys, str) else keys
        asc = p.get("ascending", not top)
        if (type(asc) is not bool or not isinstance(keys, list) or not keys
                or not all(isinstance(k, str) and k in fields for k in keys)
                or any(k.startswith("__sort_key") for k in fields)):
            return None
        order = tuple(Ordering(fields[k], asc, step, ties="include" if top else "unspecified",
                               nulls="last") for k in keys)
        changes.update(order=order)
        relation = "reorder"
        if top:
            relation = "subset"
            changes.update(selected_by=state.selected_by + order, rows=(ref,), row_count=None)
    elif rule == "da_count":
        key = p.get("new_col", "count")
        if not isinstance(key, str):
            return None
        field = Field(f"{ref}.{key}", aggregation="size", population=state.rows, null_policy="include")
        return TableState(ref, {key: field}, row_count=1, rows=(ref,),
                          lineage=RowLineage((state.ref,), "group"))
    elif rule in ("da_binary", "da_lag", "da_indicator", "da_numeric", "da_window"):
        key = p.get("new_col")
        if not isinstance(key, str) or key in fields:
            return None
        sources = [p[k] for k in ("left_col", "right_col", "col") if p.get(k) is not None]
        if not all(isinstance(k, str) and k in fields for k in sources):
            return None
        group = p.get("group_cols") or []
        if not all(k in fields for k in group):
            return None
        mode = p.get("mode") or p.get("operation") or p.get("operator") or p.get("method")
        unit = {"share":"fraction","percent":"percent","fraction":"fraction"}.get(mode)
        denom = ()
        if rule == "da_window" and unit:
            denom = (state.rows or (state.ref,)) + tuple(fields[k].identity for k in group)
        if rule == "da_binary" and mode == "divide":
            denom = (fields[p["right_col"]].identity,)
        dtype = "int64" if rule == "da_indicator" else "boolean" if p.get("method") else None
        fields[key] = Field(f"{ref}.{key}", operands=tuple(fields[k].identity for k in sources),
                            population=state.rows or (state.ref,), operation=mode, unit=unit, denominator=denom,
                            dtype=dtype, null_policy="false" if rule=="da_indicator" else None)
    else:
        return None
    return replace(state, ref=ref, fields=fields, observed=False,
                   lineage=RowLineage((state.ref,), relation), **changes)
