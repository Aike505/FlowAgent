"""仅为当前选择需要的未知属性物化已提交前缀。每个端口的实体在本次运行中复用。"""

from time import perf_counter

from flowagent.core.execution.scheduler import observe_step


COLUMN_READERS = {"aggregate": "groupby", "order": "sort", "project": "select",
                  "rename": "rename", "filter": "filter"}

# Column reads follow the fixed PARROT callable interface, not the subset
# with registered state effects. Optional readers can also run without a key.
REQUIRED_COLUMN_READERS = {
    "transform_numeric", "partition_measure", "flag_outliers", "weighted_mean", "normalize_text",
    "sort_by", "select_columns", "select_ordered_window", "groupby_aggregate", "top_k",
    "lagged_change", "derive_numeric_column", "comparison_indicator", "normalize_numeric_columns",
    "drop_missing_rows", "hypothesis_test", "correlation_matrix", "descriptive_stats",
    "quantile_value", "filter_outliers_iqr", "detect_outliers_zscore", "distribution_moments",
    "extract_pattern", "parse_date_column", "filter_rows", "cast_column_types",
    "groupby", "sort", "select", "pivot", "unpivot",
                           "explode", "wide_to_long", "join", "cast"}
OPTIONAL_COLUMN_READERS = {"filter", "rename", "dropna", "deduplicate"}


def column_decision(role, names, required, missing, trigger):
    """A missing field matters only if its presence can change a candidate argument."""
    reader = COLUMN_READERS.get(role)
    if trigger == "schema":
        return "schema" if missing or (not required and reader in names) else None
    candidates = set(names)
    readers = candidates & (REQUIRED_COLUMN_READERS | OPTIONAL_COLUMN_READERS)
    if role == "head" or not readers:
        return None
    if missing:
        return "required_field"
    if not required and (reader or candidates & REQUIRED_COLUMN_READERS):
        return "field_domain"
    return None


def read_property(need, state, summary):
    """Answer from current facts only. None means unresolved, including unsupported labels."""
    prop, target = need.property, need.target
    if prop == "semantic":
        return None
    if prop == "row_count":
        return state.row_count
    if prop == "column_domain":
        return list(state.fields) if state.complete and state.flat else None
    if target not in state.fields:
        return {"exists": False} if state.complete and state.flat else None
    if prop == "field_exists":
        return {"exists": True}
    if prop == "dtype":
        return state.fields[target].dtype
    if prop == "missing_count" and state.flat and summary:
        return next((c.get("missing") for c in summary["columns"] if c["name"] == target), None)
    return None


class ObservationDeferred(Exception):
    """A pending choice can be retried with evidence. It is not a semantic conflict."""


def pending_uses(decisions, node, parameters):
    """Restrict unresolved reads to the proposed call, including collection input ports."""
    pending = []
    for item in decisions:
        if item["evidence"] is not None:
            continue
        for use in item["uses"]:
            if use["operator"] != node["operator_name"]:
                continue
            bound = node["input_bindings"].get(use["port"])
            if item["ref"] not in (bound if isinstance(bound, list) else [bound]):
                continue
            param = use["parameter"]
            if param is not None and parameters.get(param) is None:
                continue
            pending.append({**{k: item[k] for k in ("ref", "property", "target", "outcome")},
                            **{k: use[k] for k in ("port", "parameter", "condition")}})
    return pending


class SelectiveObservation:
    def __init__(self, operators, tables, budget):
        self.operators = operators
        self.execute = observe_step
        self.tables = dict(tables)
        self.budget = budget
        self.events = []
        self.cache_hits = 0

    def uncached_prefix(self, ref, nodes):
        """Count each shared ancestor once, without executing a partial probe."""
        pending, seen = [ref], {}
        while pending:
            current = pending.pop()
            if current in self.tables:
                continue
            # A multi-port producer materializes all its outputs in one execution.
            producer = nodes[current]
            key = producer.get("step_id", current)
            if key in seen:
                continue
            seen[key] = current
            for source in nodes[current]["input_bindings"].values():
                pending.extend(source if isinstance(source, list) else [source])
        return set(seen.values())

    def resolve(self, needs, states, nodes, inference, materialize):
        """Share a read across decisions. Recheck after each prefix, including its other outputs."""
        reads = {}
        for need in needs:
            key = (need.ref, need.property, need.target)
            _, uses = reads.setdefault(key, (need, []))
            uses.append(need.model_dump(include={"operator", "port", "parameter", "impact", "condition"}))

        def lookup(need):
            ref = need.ref
            summary = None
            if need.property == "missing_count":
                summary = inference.evidence(ref, states, nodes).get("observed_summary")
            return read_property(need, states[ref], summary)

        # Preserve what was answerable before any read, including zero and
        # negative facts. A single execution may answer several other questions.
        prior = {key: lookup(need) for key, (need, _) in reads.items()}
        decisions = []
        # Stable within each group. A speculative read must not consume the last
        # execution ahead of a question tied to an explicit user condition.
        ordered = sorted(reads.values(), key=lambda pair: not any(u["condition"] for u in pair[1]))
        for need, uses in ordered:
            ref = need.ref
            before = self.budget
            cost = 0
            if need.property == "semantic":
                outcome = "not_observable"
            elif lookup(need) is not None:
                outcome = "already_known"
            elif ref in self.tables:
                outcome = "unresolved"
            else:
                cost = len(self.uncached_prefix(ref, nodes))
                if cost > before:
                    outcome = "budget_deferred"
                else:
                    materialize(ref, purpose=need.property)
                    outcome = "resolved"
            decisions.append({"ref": ref, "property": need.property, "target": need.target,
                              "uses": uses, "outcome": outcome, "prefix_cost": cost,
                              "early_executions": before - self.budget})
        # Earlier evidence may itself have been invalidated by an ancestor observation.
        for decision, (need, _) in zip(decisions, ordered):
            decision["evidence"] = lookup(need)
            evidence = decision["evidence"]
            original = prior[(need.ref, need.property, need.target)]
            if evidence is None:
                decision["evidence_source"] = "unresolved"
            elif original == evidence:
                decision["evidence_source"] = "prior"
            elif decision["early_executions"]:
                decision["evidence_source"] = "direct_observation"
            else:
                decision["evidence_source"] = "shared_observation"
            if evidence is not None:
                if decision["outcome"] != "already_known":
                    decision["outcome"] = "resolved"
            elif decision["outcome"] in ("already_known", "resolved"):
                decision["outcome"] = "unresolved"
        return decisions

    def observe(self, ref, nodes, states, *, needed, final=False, _prefix=False, purpose="schema"):
        """Budget counts extra operator executions before the final result is requested."""
        if ref in self.tables:
            self.cache_hits += 1
            return True
        if not needed or (not final and not _prefix and purpose == "schema" and states[ref].complete):
            return False
        node = nodes[ref]
        for source in node["input_bindings"].values():
            for parent in source if isinstance(source, list) else [source]:
                if parent in self.tables:
                    self.cache_hits += int(parent in nodes)
                    continue
                if not self.observe(
                        parent, nodes, states, needed=True, final=final, _prefix=True, purpose=purpose):
                    return False
        if not final and self.budget <= 0:
            return False
        started = perf_counter()
        try:
            outputs = self.execute(self.operators, node, self.tables)
        except Exception as exc:
            self.events.append({"ref": ref, "purpose": "result" if final else purpose,
                                "seconds": perf_counter() - started, "outputs": [],
                                "error_type": type(exc).__name__, "status": "failed"})
            raise
        if not final:
            self.budget -= 1
        from ..table_profile import reconcile
        affected,conflicts,versions = [],{},{}
        for port, table in outputs.items():
            target = f"step_{node['step_id']}.{port}"
            if target in states:
                states[target],issues = reconcile(states[target],table)
                versions[target] = states[target].provenance()
                if issues:
                    conflicts[target]=issues
                affected.append(target)
        self.events.append({"ref": ref, "purpose": "result" if final else purpose,
                            "seconds": perf_counter() - started, "columns": list(states[ref].fields),
                            "outputs": affected, "versions":versions, "conflicts":conflicts})
        return True
