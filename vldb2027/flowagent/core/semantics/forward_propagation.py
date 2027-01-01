"""Local, conditional postconditions for successful calls. Never execute on sample data."""

from dataclasses import replace

from .table_state import Field, Ordering, RowLineage, TableState


REDUCTIONS = {"mean", "sum", "min", "max", "count", "median", "nunique"}


def directions(params):
    by = params["by"]
    flags = params.get("ascending")
    return flags if isinstance(flags, list) and len(flags) == len(by) else [True] * len(by)


def _names(items):
    return (isinstance(items, list) and all(isinstance(x, str) for x in items)
            and len(items) == len(set(items)))


def _remap(state, ref, fields, *, complete, rewritten=()):
    """Shared postconditions for row-preserving column transformations.

    Hiding a field removes a visible key but does not undo the sort that selected
    rows. Rewriting the value can additionally invalidate grain and ordering.
    """
    visible = {f.identity for f in fields.values()}
    return replace(state, ref=ref, observed=False, fields=fields, complete=complete,
                   lineage=RowLineage((state.ref,), "preserve"),
                   keys=state.keys if set(state.keys) <= visible else (),
                   grain=() if set(state.grain).intersection(rewritten) else state.grain,
                   order=() if any(k.field.identity in rewritten for k in state.order) else state.order)


def forward_propagation(contract, inputs, params, step):
    """F_o returns a state for every declared port. PARROT effects target out_1 only."""
    outputs = {port: TableState(f"step_{step}.{port}", {}, False, flat=False)
               for port in contract.outputs}
    args = contract.effective(params)
    # The difference card accepts scalar parameters as well as bound artifacts.
    if contract.effect == "da_difference_between_values":
        args.update({k: inputs[k] for k in ("left", "right") if k in inputs})
    if not (contract.effect and contract.applicable(inputs, args)):
        return outputs
    if contract.effect.startswith("da_") and len(outputs) == 1:
        from .analytical_transfers import predict
        port, unknown = next(iter(outputs.items()))
        result = predict(contract, inputs, args, step, unknown.ref)
        if result is not None:
            outputs[port] = result
            return outputs
    if "out_1" in outputs:
        unknown = outputs["out_1"]
        result = _transfer(contract.effect, inputs, args, step, unknown.ref) or unknown
        if contract.name == "select_rows" and result.complete:
            result = replace(result, row_count=1, selected_by=result.selected_by + result.order)
        outputs["out_1"] = result
    return outputs


def _transfer(rule, inputs, p, step, ref):
    if rule in ("match_v1", "append_v1"):
        left, right = inputs.get("left"), inputs.get("right")
        if isinstance(left, TableState) and isinstance(right, TableState):
            return _combine(rule, left, right, p, ref)
        return None
    state = inputs.get("df")
    if not isinstance(state, TableState):
        return None
    if rule.startswith("da_"):
        from .analysis_effects import transfer
        return transfer(rule, state, p, step, ref)
    fields = state.fields

    def keep(relation="preserve", **changes):
        # Only for transformations preserving the other facts. A selection changes
        # the population even if the actual table happens to contain the same rows.
        if relation == "subset":
            changes.setdefault("row_count", None)
            changes["rows"] = (ref,)
        return replace(state, ref=ref, observed=False,
                       lineage=RowLineage((state.ref,), relation), **changes)

    if rule == "filter_v1" and not p.get("condition"):
        return keep()
    if rule in ("filter_v1", "subset_v1", "head_v1"):
        if rule == "head_v1":
            k = p.get("k")
            n = state.row_count
            count = None
            if type(k) is int and n is not None:
                count = min(n, k) if k >= 0 else max(0, n + k)
            return keep("subset", row_count=count, selected_by=state.selected_by + state.order)
        # First/last duplicate retention, like head, may depend on prior ordering.
        selected = state.selected_by + state.order if p.get("keep") in ("first", "last") else state.selected_by
        return keep("subset", selected_by=selected)
    if rule == "order_v1":
        keys = p.get("by")
        if not _names(keys) or not keys:
            return None
        order = []
        for key, asc in zip(keys, directions(p), strict=True):
            if key not in fields or type(asc) is not bool:
                break  # an unknown primary key never promotes a secondary one
            order.append(Ordering(fields[key], asc, step))
        return keep("reorder", order=tuple(order))
    if not state.flat:
        return None
    if rule == "projection_v1":
        cols = p.get("columns")
        if not _names(cols):
            return None
        visible = {c: fields[c] for c in cols if c in fields}
        return _remap(state, ref, visible, complete=state.complete or len(visible) == len(cols))
    if rule == "rename_v1":
        mapping = p.get("rename_map", {})
        if not isinstance(mapping, dict) or not all(isinstance(c, str) for c in (*mapping, *mapping.values())):
            return None
        # Unseen labels may collide with a target name, but cannot invalidate
        # unrelated columns. Keep only names whose origin is unambiguous.
        candidates = set(fields)
        if not state.complete:
            candidates.update(mapping)
            candidates.update(mapping.values())
        seen, collisions = set(), set()
        for name in candidates:
            target = mapping.get(name, name)
            if target in seen:
                collisions.add(target)
            seen.add(target)
        renamed = {mapping.get(c, c): f for c, f in fields.items() if mapping.get(c, c) not in collisions}
        out = _remap(state, ref, renamed, complete=state.complete and not collisions)
        return replace(out, flat=False) if collisions else out
    if rule == "rewrite_v1":
        col = p.get("column")
        if not isinstance(col, str):
            return None
        old = fields.get(col)
        if not old:
            return keep() if not state.complete else None
        # Coercion can merge values. Never claim the old key or order on the new field.
        changed = {**fields, col: Field(f"{ref}.{col}", operand=old.identity)}
        return _remap(state, ref, changed, complete=state.complete, rewritten=(old.identity,))
    if rule == "grouped_aggregate_v1":
        return _aggregate(state, p, ref)
    if rule == "pivot_v1":
        # The wrapper selects the first index column. New value labels depend on data.
        index = p.get("index")
        if isinstance(index, list) and index:
            index = index[0]
        if (isinstance(index, str) and index in fields and isinstance(p.get("aggfunc"), str)
                and p["aggfunc"] in REDUCTIONS):
            return TableState(ref, {index: replace(fields[index], dtype=None)}, False,
                              rows=(ref,), lineage=RowLineage((state.ref,), "group"))
    if rule == "melt_v1":
        ids, values = p.get("id_vars"), p.get("value_vars")
        label, value = p.get("var_name"), p.get("value_name")
        if (_names(ids) and ids and _names(values) and values and _names(ids + [label, value])
                and not set(ids).intersection(values) and set(ids + values) <= fields.keys()):
            result = {k: replace(fields[k], dtype=None) for k in ids}
            result[label] = Field(f"{ref}.{label}")
            result[value] = Field(f"{ref}.{value}", operands=tuple(fields[k].identity for k in values),
                                  dtype="string")
            count = state.row_count * len(values) if state.row_count is not None else None
            return TableState(ref, result, rows=(ref,), row_count=count,
                              lineage=RowLineage((state.ref,), "expand"))
    return None


def _aggregate(state, p, ref):
    by, agg = p.get("by"), p.get("agg")
    fields = state.fields
    if (not _names(by) or not by or not isinstance(agg, dict) or not agg
            or not _names(by + list(agg))
            or not all(isinstance(fn, str) and fn in REDUCTIONS
                       for fn in agg.values())):
        return None  # transforms and nested column labels have different semantics
    known_keys = all(k in fields and fields[k].dtype != "category" for k in by)
    keys = tuple(fields[k].identity for k in by) if known_keys else ()
    result = {k: replace(fields[k], dtype=None) for k in by if k in fields}
    for column, fn in agg.items():
        source = fields.get(column)
        if source:
            result[column] = Field(f"{ref}.{column}",
                                   source.source if keys and not source.aggregation else None,
                                   fn, keys, state.rows, null_policy="skip", operand=source.identity)
    return TableState(ref, result, len(result) == len(by) + len(agg), grain=keys, keys=keys,
                      rows=(ref,), lineage=RowLineage((state.ref,), "group"))


def _combine(rule, left, right, p, ref):
    """Two parents may refer to the same version. Never collapse them into a set."""
    parents = (left.ref, right.ref)
    a, b = left.fields, right.fields
    if rule == "append_v1":
        distinct = p.get("how") == "distinct"
        count = None
        if not distinct and left.row_count is not None and right.row_count is not None:
            count = left.row_count + right.row_count
        complete = left.complete and right.complete
        fields = {}
        for name in {**a, **b}:
            operands = tuple(s[name].identity for s in (a, b) if name in s) if complete else ()
            fields[name] = Field(f"{ref}.{name}", operands=operands)
        return TableState(ref, fields, complete, rows=(ref,), row_count=count, flat=left.flat and right.flat,
                          lineage=RowLineage(parents, "distinct" if distinct else "append"))

    # Even a one-to-many match may change a later mean. Preserve operand references
    # without asserting uniqueness, original grain, original dtype or equal populations.
    unknown = TableState(ref, {}, False, rows=(ref,), lineage=RowLineage(parents, "match"), flat=False)
    x, y, suffixes = p.get("left_on"), p.get("right_on"), p.get("suffixes")
    if (not left.complete or not right.complete or not isinstance(x, str) or not isinstance(y, str)
            or x not in a or y not in b or not isinstance(suffixes, (tuple, list)) or len(suffixes) != 2
            or not all(isinstance(s, str) for s in suffixes)
            or p.get("how") not in ("inner", "left", "right", "outer")):
        return unknown
    shared = a.keys() & b.keys()
    result = {}
    for side, (fields, suffix) in enumerate(zip((a, b), suffixes, strict=True)):
        for name, field in fields.items():
            if name == x == y:
                if not side:
                    result[name] = Field(f"{ref}.{name}", operands=(a[x].identity, b[y].identity))
                continue
            label = name + suffix if name in shared else name
            if label in result:
                return unknown
            result[label] = Field(f"{ref}.{label}", operand=field.identity)
    if len(result) != len(a) + len(b) - int(x == y):
        return unknown
    return replace(unknown, fields=result, complete=True, flat=True)
