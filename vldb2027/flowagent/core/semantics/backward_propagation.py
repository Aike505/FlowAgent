"""沿暂定计划把输出要求传回比较键。遇到分支或未知变换，不对共享前缀强加条件。"""

from dataclasses import dataclass

from .analytical_intent import AnalyticalIntent

OPERATOR_ROLES = {"sort_by": "order", "groupby_aggregate": "aggregate", "select_rows": "head",
                  "select_columns": "project", "filter_rows": "filter", "drop_missing_rows": "filter",
                  "sort": "order", "topk": "head", "groupby": "aggregate",
                  "select": "project", "rename": "rename", "filter": "filter"}


@dataclass(frozen=True)
class Demand:
    intent: AnalyticalIntent
    role: str
    path: tuple[int, ...]  # from result towards input
    plan: str
    scope_issue: str = ""

    @property
    def ascending(self):
        return self.intent.goal == "min"


def _scope_issue(nodes, roles, intent):
    """A single extracted goal cannot identify which of several rankings it governs."""
    sequence = [roles.get(sid) for sid in nodes]
    if sequence.count("order") != 1 or sequence.count("head") != 1:
        return "ambiguous ranking steps"
    if any(role not in OPERATOR_ROLES.values() for role in sequence):
        return "incomplete plan roles"
    for step in nodes.values():
        parents = step.get("dependencies", ())
        if (len(parents) + len(step.get("input_artifacts", ())) > 1
                or any(parent not in nodes for parent in parents)):
            return "ambiguous input path"
    if not (intent.verified or intent.single_goal):
        return "unresolved question scope"
    return ""


def backward_propagation(steps, roles, intent, plan="primary"):
    """Infer requirements for the direct order → head family, before binding any calls."""
    if not steps or intent.goal not in ("min", "max"):
        return {}
    nodes = {s["step_id"]: s for s in steps}
    # The list's last element need not be the designated answer. Without
    # an explicit output binding, infer a root only for a single-sink plan.
    consumed = {k for s in steps for k in s.get("dependencies", ())}
    terminals = set(nodes) - consumed
    if len(terminals) != 1:
        return {}
    sid = terminals.pop()
    scope_issue = _scope_issue(nodes, roles, intent)
    path, demands = [], {}
    need = "head"
    while sid in nodes and sid not in path:
        path.append(sid)
        role = roles.get(sid)
        if role == need:
            demands[sid] = Demand(intent, role, tuple(path), plan, scope_issue)
            if need == "aggregate":
                break
            need = "order" if role == "head" else "aggregate"
        elif role not in ("project", "rename"):
            break
        parents = nodes[sid].get("dependencies", [])
        if len(parents) != 1 or nodes[sid].get("input_artifacts"):
            break
        sid = parents[0]
    return demands if any(d.role == "order" for d in demands.values()) else {}


@dataclass(frozen=True)
class ColumnDemand:
    """Necessary output labels within one plan, with explicit alternative guards."""
    columns: tuple[str, ...]
    clause: str
    path: tuple[int, ...]
    plan: str
    # At these steps only the listed candidates pass this requirement to their input.
    guards: tuple[tuple[int, tuple[str, ...]], ...]

    @property
    def necessary(self):
        return bool(self.clause and not self.guards)


def inherits_columns(contract):
    """Under these checked effects every output label must occur on df."""
    return (contract is not None and contract.outputs == ("out_1",)
            and contract.required_ports == ("df",) and contract.effect in {
                "da_project", "da_top", "da_sort", "projection_v1", "order_v1", "head_v1", "filter_v1", "subset_v1", "rewrite_v1"})


def column_demands(steps, intent, pools, contracts, plan="primary"):
    """Propagate through the visible plan only. Transfer through a union of
    alternatives is necessary only if every alternative requires the label.
    """
    if not intent.output_columns:
        return {}
    nodes = {s["step_id"]: s for s in steps}
    sinks = set(nodes) - {i for s in steps for i in s.get("dependencies", ())}
    if len(sinks) != 1:
        return {}
    sid = sinks.pop()
    result, path, guards = {}, (), ()
    while sid in nodes and sid not in result:
        path += (sid,)
        result[sid] = ColumnDemand(intent.output_columns, intent.output_clause, path, plan, guards)
        parents = nodes[sid].get("dependencies", ())
        if len(parents) != 1 or nodes[sid].get("input_artifacts"):
            break
        names = pools.get(sid, ())
        passing = tuple(n for n in names if inherits_columns(contracts.get(n)))
        if not passing:
            break
        if len(passing) != len(names):
            guards += ((sid, passing),)
        sid = parents[0]
    return result
