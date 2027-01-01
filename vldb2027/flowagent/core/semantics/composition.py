"""串联单次求解的规划、端口状态和绑定检查。所有证据随该次运行释放。"""

from dataclasses import asdict, replace

from .backward_propagation import OPERATOR_ROLES, backward_propagation, column_demands, inherits_columns
from .binding_domain import (Binding, Decision, allowed_bindings, binding_domain, check_call,
                             label_evidence, output_evidence, ranking_evidence, repair_options)
from .forward_propagation import directions, forward_propagation
from .operator_contract import OperatorContract
from .selective_observation import (ObservationDeferred, SelectiveObservation, column_decision,
                                    pending_uses)
from .table_state import TableState


class SemanticConflict(ValueError):
    """An effective call contradicted the active plan."""


class SemanticComposition:
    def __init__(self, operators, tables, steps, intent, roles, *, mode="guide",
                 policy="predict", budget=4, weight=0.0, retrieval=None, observation_trigger="decision", reselect=False,
                 inference=None, backward=True, contracts=True, guidance="D0", input_states=None):
        if guidance not in ("D0", "D1", "D2", "D3"):
            raise ValueError("Unknown analytical guidance mode")
        self.guidance = guidance
        if observation_trigger == "needs" and (inference is None or policy != "selective" or mode != "guide"):
            raise ValueError("needs requires selective guide and hybrid inference")
        if observation_trigger == "contract" and (policy != "selective" or mode != "guide"):
            raise ValueError("contract requires selective guide")
        self.inference = inference
        self.contracts = {n: OperatorContract.from_card(v["card"]) for n, v in operators.items()}
        self.backward = backward
        if not contracts:
            self.contracts = {n: replace(c, effect=None, column_reads=None) for n, c in self.contracts.items()}
        self.consumers = {}
        if input_states is not None and set(input_states)!=set(tables):
            raise ValueError("Input state mismatch")
        self.states = dict(input_states) if input_states is not None else {ref: TableState.input(ref, df.columns, df.dtypes.astype(str).to_dict(), len(df))
                       for ref, df in tables.items()}
        self.intent, self.roles = intent, roles
        self.demands = backward_propagation(steps, roles, intent) if backward else {}
        self.steps, self.column_requirements = steps, {}
        self.mode, self.policy, self.weight = mode, policy, weight
        self.reselect = reselect
        self.observation_trigger = observation_trigger
        self.retrieval = retrieval or {}
        self.observer = SelectiveObservation(operators, tables, budget)
        self.nodes = {}
        self.semantic_questions = {}  # unresolved meanings, scoped to an input version and decision
        self.sort_options = {}
        self.trace = {"input_versions":{k:v.provenance() for k,v in self.states.items()},"guidance": guidance, "backward": backward, "contracts": contracts, "intent": asdict(intent), "roles": roles, "policy": policy, "mode": mode,
                      "weight": weight, "budget": budget, "observation_trigger": observation_trigger, "reselect": reselect, "steps": {}, "observations": self.observer.events}

    def update_plan(self, steps, intent, roles, plan="primary"):
        """Recompute only plan-conditioned demands; committed table facts are unchanged."""
        self.intent, self.roles = intent, roles
        self.demands = backward_propagation(steps, roles, intent, plan) if self.backward else {}
        self.consumers.clear()
        self.steps, self.column_requirements = steps, {}
        self.sort_options.clear()
        self.semantic_questions.clear()
        self.trace.update(intent=asdict(intent), roles=roles, current_plan=plan)

    def set_candidate_pools(self, pools):
        """Rebuild from the visible pools, never from future selected calls."""
        if not self.backward:
            return
        # Child requirements are tentative, especially across branches. They can
        # inform a proposal but cannot establish a hard constraint by themselves.
        self.consumers.clear()
        for child in self.steps:
            cid = child["step_id"]
            for parent in child.get("dependencies", ()):
                self.consumers.setdefault(parent, []).append({
                    "step": cid, "goal": child.get("intent", ""),
                    "reads": child.get("required_fields", []),
                    "alternatives": list(pools.get(cid, ()))[:3]})
        self.column_requirements = column_demands(
            self.steps, self.intent, pools, self.contracts, self.trace.get("current_plan", "primary"))

    def demand_for(self, sid):
        """A tentative single ranking may already have been contradicted by the prefix."""
        demand = self.demands.get(sid)
        if demand and not demand.scope_issue:
            for node in self.nodes.values():
                if node["step_id"] == sid:
                    break
                role = self.roles.get(node["step_id"])
                if OPERATOR_ROLES.get(node["operator_name"]) != role:
                    return replace(demand, scope_issue="prefix contradicts planned roles")
        return demand

    def _resolve_needs(self, step, goal, refs, names, demand, entry):
        from .information_need import InformationNeed, propose_needs

        sid = step["step_id"]
        # A materialized table does not answer a question about meaning. Keep
        # retried conditions local to that step and other consumers' hints advisory.
        previous = [(key[0], q) for ref in dict.fromkeys(refs)
                    for key, q in self.semantic_questions.get(ref, {}).items()]
        if previous:
            meanings = dict.fromkeys((q.ref, q.target) for _, q in previous)
            entry["prior_unknowns"] = [{"ref": ref, "target": target} for ref, target in meanings]
        if all(r in self.observer.tables for r in refs):
            report = {"skipped": "inputs_materialized"}
            needs = [q for owner, q in previous if owner == sid and q.operator in names
                     and (not q.condition or q.condition in goal)]
        else:
            needs, report = propose_needs(
                self.inference, step, goal, names, self.observer.operators,
                {r: self.states[r] for r in refs}, self.nodes,
                demand if demand and not demand.scope_issue else None,
                output_requirement=entry.get("output_requirement"))
            # The selected operator remains open. A confirmed condition applies
            # only when the eventual call selects this candidate and input.
            requirement = self.column_requirements.get(sid)
            if requirement and requirement.necessary:
                for ref, checks in entry["input_evidence_before"].items():
                    if "conflict" in checks.values():
                        continue
                    for column, status in checks.items():
                        if status == "unknown":
                            for name in entry["output_requirement"]["inheriting_candidates"]:
                                needs.append(InformationNeed(
                                    operator=name, port="df", parameter=None, ref=ref,
                                    property="field_exists", target=column,
                                    impact="Required output label cannot be created on this path"))
            for q in needs:
                if q.property == "semantic":
                    key = (sid, q.operator, q.port, q.parameter, q.target)
                    self.semantic_questions.setdefault(q.ref, {})[key] = q
        entry["information_needs"] = report
        entry["observation_decisions"] = self.observer.resolve(
            needs, self.states, self.nodes, self.inference, self._observe)

    def prepare(self, step, refs, names, *, goal=""):
        """Inspect only missing data properties that can affect the upcoming choice."""
        sid = step["step_id"]
        demand = self.demand_for(sid)
        self.sort_options.pop(sid, None)  # Evidence or plan may have changed.
        entry = self.trace["steps"][sid] = {"pool": names, "plan": asdict(demand) if demand else None}
        required = step.get("required_fields", [])
        role = self.roles.get(sid)
        requirement = self.column_requirements.get(sid)
        if requirement:
            inheriting = [n for n in names if inherits_columns(self.contracts.get(n))]
            entry["output_requirement"] = {**asdict(requirement), "necessary": requirement.necessary,
                                           "inheriting_candidates": inheriting}
            entry["input_evidence_before"] = {
                r: label_evidence(self.states[r], requirement.columns) for r in refs}
            if requirement.necessary and inheriting and self.mode == "guide":
                required = list(dict.fromkeys([*required, *requirement.columns]))
        if self.guidance == "D3" and self.backward and self.mode == "guide":
            from .analytical_guidance import shared_reads
            relevant = shared_reads(self.consumers.get(sid, ()))
            if relevant and len(refs)==1 and not self.states[refs[0]].complete:
                required = list(dict.fromkeys([*required, *relevant]))
        entry["reads"] = {"role": role, "required_fields": required}
        if self.observation_trigger == "needs":
            self._resolve_needs(step, goal, refs, names, demand, entry)
        elif self.observation_trigger == "contract":
            from .contract_observation import resolve_contract
            resolve_contract(self, entry, step, refs, names, required)
        elif self.policy == "selective":
            for ref in dict.fromkeys(refs):
                state = self.states[ref]
                prior = state
                missing = [key for key in required if key not in state.fields]
                reason = None if state.complete or hasattr(state,"kind") else column_decision(
                    role, names, required, missing, self.observation_trigger)
                before = self.observer.budget
                cost = len(self.observer.uncached_prefix(ref, self.nodes)) if reason else 0
                requested = bool(reason) and (self.observation_trigger == "schema" or cost <= before)
                if requested:
                    self._observe(ref)
                    state = self.states[ref]
                if reason and not state.complete:
                    outcome = "unresolved"
                    entry.setdefault("unresolved_schema", []).append(ref)
                elif requested:
                    outcome = "resolved"
                    entry.setdefault("resolved", {})[ref] = {
                        "present": [k for k in required if k in state.fields],
                        "absent": [k for k in required if k not in state.fields]}
                else:
                    outcome = "already_known" if state.complete or (required and not missing) else "not_read"
                # Only compare the properties that the current choice actually reads.
                newly_known = state.complete and not prior.complete
                evidence = {k: ("present" if k in state.fields else "absent")
                            for k in missing} if newly_known else {}
                entry.setdefault("observation_decisions", []).append({
                    "resolved_fields": evidence,
                    "domain_resolved": bool(newly_known and not required),
                    "budget_deferred": bool(reason and not requested),
                    "early_executions": before - self.observer.budget,
                    "ref": ref, "required_unknown": missing if not state.complete or requested else [],
                    "trigger": requested, "outcome": outcome, "reason": reason, "prefix_cost": cost,
                    "budget_before": before, "budget_after": self.observer.budget})
        states = {ref: self.states[ref] for ref in refs}
        hints = {}
        allowed = []
        if self.mode == "guide":
            hints = {"role": role, "inputs": {r: s.semantic_view() for r, s in states.items()}}
            if self.consumers.get(sid):
                entry["consumers"] = self.consumers[sid]
                hints["tentative_downstream_uses"] = self.consumers[sid]
            if self.observation_trigger in ("needs", "contract"):
                # Only send checked evidence and outstanding questions, never model rationales.
                hints["property_checks"] = [
                    {**{k: item[k] for k in ("ref", "property", "target", "outcome", "evidence")},
                     "uses": [{k: u[k] for k in ("operator", "port", "parameter", "condition")}
                              for u in item["uses"]]}
                    for item in entry["observation_decisions"]]
                if entry.get("prior_unknowns"):
                    hints["unverified_meanings"] = entry["prior_unknowns"]
                if entry.get("information_needs", {}).get("errors"):
                    hints["needs_incomplete"] = True
            if demand and not demand.scope_issue:
                hints["request"] = asdict(self.intent)
            elif demand:
                hints["scope_issue"] = demand.scope_issue
        if requirement:
            checks = {r: label_evidence(s, requirement.columns) for r, s in states.items()}
            entry["input_evidence_after"] = checks
            if self.mode == "guide":
                hints["output_requirement"] = entry["output_requirement"]
                hints["input_label_checks"] = checks
                if requirement.necessary and checks and all("conflict" in x.values() for x in checks.values()):
                    # Only rule out a whole operator if no available df could supply the labels.
                    names = [n for n in names if n not in inheriting]
        if (demand and demand.role == "order" and "sort" in names and states
                and all(s.complete for s in states.values())):
            active = [demand] if self.mode == "guide" else []
            decisions = binding_domain(states, active)
            entry["domain"] = [{**asdict(b), **asdict(d)} for b, d in decisions.items()]
            if self.mode in ("guide", "structure"):
                allowed = allowed_bindings(decisions, self.weight)
                if not allowed:
                    entry["empty_sort_domain"] = True
                    names = [n for n in names if n != "sort"]
                elif len(allowed) <= 128:
                    self.sort_options[sid] = set(allowed)
                    hints["sort_options"] = [asdict(b) for b in allowed]
                    hints["scope"] = "Allowed (df, primary key, first direction) for sort only."
                else:
                    entry["deferred"] = "wide sort domain"
                    allowed = []
        if self.weight and self.mode == "guide" and demand and sid in self.retrieval:
            scores = self.retrieval[sid]
            role_name = {"order": "sort", "aggregate": "groupby", "head": "topk"}[demand.role]
            combined = {n: (scores.get(n, 0) + 1) / 2 + self.weight * (n == role_name) for n in names}
            entry["reranking"] = combined
            names = sorted(names, key=combined.get, reverse=True)
        if self.guidance != "D0" and self.mode == "guide":
            from .analytical_guidance import advise
            if len(states)>1 and any(len(self.contracts[n].required_ports)>1 for n in names):
                sources = {}
                for ref,state in states.items():
                    producer = self.nodes.get(ref,{})
                    sources[ref] = {"producer":producer.get("operator_name","input"),
                                    "population":state.rows or (ref,), "grain":state.grain}
                    if producer.get("operator_name")=="filter_rows":
                        sources[ref]["predicate"]=producer["suggested_params"].get("condition")
                hints["port_sources"]=sources
                hints["sample_rule"]="For independent samples use the intended distinct populations and raw observations. Never substitute a summary for a sample."
                entry["port_sources"]=sources
            if self.backward and self.guidance in ("D2","D3"):
                names = advise(names, states, self.contracts, self.consumers.get(sid, ()),
                               self.retrieval.get(sid, {}), entry, hints)
            if demand and not demand.scope_issue and demand.role == "order" and "sort_by" in names:
                options = binding_domain(states, [demand])
                feasible = [asdict(b) for b,d in options.items() if d.status != "conflict"]
                if feasible and len(feasible) <= 32:
                    hints["sort_by_options"] = feasible
                entry["infeasible_bindings"] = len(options)-len(feasible)
                if not feasible and options and all(s.complete for s in states.values()):
                    names = [n for n in names if n != "sort_by"]
                    entry["empty_sort_domain"] = True
        if self.backward and self.mode=="guide" and hasattr(self,"flow_demands"):
            from .dag_guidance import guide
            names = guide(self,step,names,hints,states,entry)
        entry["excluded"] = {n: ("empty ranking domain" if n in ("sort","sort_by") and entry.get("empty_sort_domain")
                                  else "required output unavailable") for n in entry["pool"] if n not in names}
        entry["candidates"] = names
        return names, hints, allowed

    def check(self, node):
        sid, name = node["step_id"], node["operator_name"]
        inputs, params = node["input_bindings"], node["suggested_params"]
        outputs = self._predict(node)
        output = outputs.get("out_1") or next(iter(outputs.values()))
        entry = self.trace["steps"].setdefault(sid, {})
        demand = self.demand_for(sid)
        decision = check_call(name, inputs, params, self.states, demand, output)
        requirement = self.column_requirements.get(sid)
        if self.guidance != "D0":
            from .analytical_guidance import inspect_inputs, scope_match
            decision = inspect_inputs(name, inputs, params, self.states) or decision
            if name=="independent_ttest" and inputs.get("sample_a")==inputs.get("sample_b"):
                entry["shared_sample_source"] = True
            if demand and not demand.scope_issue and demand.intent.group and demand.role == "aggregate":
                entry["group_alignment"] = {k:scope_match(v, group=demand.intent.group).status
                                            for k,v in output.fields.items() if v.aggregation}
            if entry.get("advisory_reads"):
                entry["downstream_alignment"] = label_evidence(output, entry["advisory_reads"]["common"])
        checks = output_evidence(self.contracts[name], params, output, requirement)
        if checks:
            entry["output_evidence"] = checks
            if requirement.necessary:
                missing = tuple(c for c, status in checks.items() if status == "conflict")
                if missing:
                    prior = decision.reasons if decision.status == "conflict" else ()
                    decision = Decision("conflict", (*prior, "required output absent", *missing), -1)
                elif "unknown" in checks.values() and decision.status == "supported":
                    decision = Decision("unknown", ("required output unresolved",))
        outside = False
        if name == "sort" and params.get("by"):
            chosen = Binding(inputs["df"], params["by"][0], directions(params)[0])
            entry["ranking_evidence"] = ranking_evidence(chosen, self.states[chosen.ref], demand)
            outside = sid in self.sort_options and chosen not in self.sort_options[sid]
            if outside and decision.status != "conflict":
                decision = Decision("conflict", ("outside joint domain",))
        # Record only a provable loss. An incomplete or opaque derivation is inconclusive.
        source = self.intent.source
        parent = self.states.get(inputs.get("df")) if isinstance(inputs.get("df"), str) else None
        if (self.backward and parent and parent.complete and output.complete and source
                and (self.intent.source_known or self.intent.verified)
                and any(f.source == source for f in parent.fields.values())
                and all(f.source and f.source != source for f in output.fields.values())):
            entry["source_removed"] = {"source": source, "input": parent.ref, "output": output.ref}
        entry.update(operator=name, inputs=inputs, parameters=params, decision=asdict(decision),
                     effect=self.contracts[name].effect, predicted=asdict(output),
                     provenance=output.provenance())
        if "dag_use" in entry:
            from .dag_guidance import assess
            assess(entry,output,name,params)
        rejected = outside or (decision.status == "conflict" and self.mode in ("post", "guide"))
        revision = entry.get("revision")
        if revision and "chosen" in revision:
            revision["recheck"] = {"semantic": asdict(decision), "accepted": not rejected}
            revision["outcome"] = "recheck_failed" if rejected else "accepted"
        if rejected:
            raise SemanticConflict(f"Step {sid} {name}: {decision.reasons}")
        return output

    def reselect_sort(self, node, choose):
        """Repair only conflicting primary arguments. Never change the table or plan."""
        sid = node["step_id"]
        entry = self.trace["steps"][sid]
        demand = self.demand_for(sid)
        if (not self.reselect or self.mode not in ("guide", "post") or node["operator_name"] != "sort"
                or not demand or demand.role != "order" or demand.scope_issue or "revision" in entry):
            return None
        params = node["suggested_params"]
        if len(params.get("by", [])) != 1:
            return None
        ref = node["input_bindings"]["df"]
        state = self.states[ref]
        if not state.complete:
            return None
        rejected = Binding(ref, params["by"][0], directions(params)[0])
        decision = entry["decision"]
        if decision["status"] != "conflict":
            return None
        evidence = entry["ranking_evidence"]
        domain = binding_domain({ref: state}, [demand])
        options = repair_options(rejected, allowed_bindings(domain, self.weight), evidence)
        revision = entry["revision"] = {
            "original": asdict(rejected), "reasons": decision["reasons"],
            "original_evidence": evidence, "original_decision": decision,
            "original_parameters": dict(params), "original_inputs": dict(node["input_bindings"]),
            "alternatives": len(options), "action": "stop", "outcome": "no_replacement",
        }
        if not options:
            return None
        if len(options) == 1 and domain[options[0]].status == "supported":
            revision["action"] = "unique_supported"
            chosen = options[0]
        else:
            revision["action"] = "propose_once"
            chosen = choose(options, revision)
            if chosen not in options:
                revision["outcome"] = "abstained" if chosen is None else "out_of_domain"
                return None
        revision.update(chosen=asdict(chosen), evidence=domain[chosen].status, outcome="proposed")
        updated = dict(params)
        if chosen.key != rejected.key:
            updated["by"] = [chosen.key]
        if chosen.ascending != rejected.ascending:
            updated["ascending"] = [chosen.ascending]
        return updated

    def _predict(self, node):
        states = {k: [self.states[r] for r in v] if isinstance(v, list) else self.states[v]
                  for k, v in node["input_bindings"].items()}
        return forward_propagation(self.contracts[node["operator_name"]], states,
                                   node["suggested_params"], node["step_id"])

    def _consumers(self, changed):
        """Committed calls are in topological order; visit only affected successors."""
        changed = set(changed)
        for ref, node in self.nodes.items():
            inputs = {r for src in node["input_bindings"].values()
                      for r in (src if isinstance(src, list) else [src])}
            if not inputs.isdisjoint(changed):
                changed.add(ref)
                yield ref, node

    def _observe(self, ref, *, final=False, purpose="schema"):
        start = len(self.observer.events)
        self.observer.observe(ref, self.nodes, self.states, needed=True, final=final, purpose=purpose)
        materialized = {r for e in self.observer.events[start:] for r in e["outputs"]}
        for event in self.observer.events[start:]:
            for r,issues in event.get("conflicts",{}).items():
                affected=[k for k,_ in self._consumers({r})]
                self.trace.setdefault("reconciliations",[]).append(
                    dict(ref=r,conflicts=issues,affected=affected))
        if not materialized:
            return
        # Trace the binding-time decision unchanged. Refresh calculated facts
        # from actual upstream evidence; seeing a column cannot restore lineage.
        for child, node in self._consumers(materialized):
            predicted = self._predict(node)[child.split(".", 1)[1]]
            actual = self.observer.tables.get(child)
            from ..table_profile import reconcile
            updated = reconcile(predicted,actual)[0] if actual is not None else predicted
            previous = self.states[child]
            if updated != previous:
                self.states[child] = updated
                self.trace["steps"][node["step_id"]]["revised_state"] = asdict(updated)
            # A parent observation can invalidate a soft hypothesis even when
            # the deterministic part of the descendant did not change.
            if actual is None and (self.inference is not None or updated != previous):
                self._publish_prediction(node, updated)

    def commit(self, node, predicted, observed=None, *, schema_hint=None, infer_for_consumer=True):
        """Keep the single-state check API. Sibling ports share one producer, never facts."""
        sid = node["step_id"]
        if self.observation_trigger == "needs":
            entry = self.trace["steps"].setdefault(sid, {})
            params = self.contracts[node["operator_name"]].effective(node["suggested_params"])
            pending = pending_uses(entry.get("observation_decisions", []), node, params)
            entry["pending_reads"] = pending
            if any(item["condition"] for item in pending):
                entry["observation_status"] = "deferred"
                raise ObservationDeferred(f"Step {sid}: unresolved evidence for a conditional choice")
            incomplete = entry.get("information_needs", {}).get("errors")
            entry["observation_status"] = "unverified" if pending or incomplete else "no_pending_reads"
        if self.observation_trigger == "contract":
            from .contract_observation import record_uses
            params = self.contracts[node["operator_name"]].effective(node["suggested_params"])
            record_uses(self.trace["steps"].setdefault(sid, {}), node, params)
        primary = predicted.ref.split(".", 1)[1]
        outputs = {primary: predicted}
        if len(self.contracts[node["operator_name"]].outputs) > 1:
            outputs = self._predict(node)
            outputs[primary] = predicted
        hypotheses = {}
        if self.inference is not None and observed is None and not infer_for_consumer:
            self.trace["steps"].setdefault(sid, {})["inference"] = {"skipped": "no_consumer"}
        elif self.inference is not None and observed is None:
            contract = self.contracts[node["operator_name"]]
            report = self.inference.infer(node, contract, self.states, self.nodes, outputs)
            self.trace["steps"].setdefault(sid, {})["inference"] = report
            hypotheses = report["hypotheses"]
            schema_hint = None  # one model prediction channel per accepted call
        old = {r for r, n in self.nodes.items() if n["step_id"] == sid}
        if old:
            descendants = list(self._consumers(old))
            for ref in old | {r for r, _ in descendants}:
                self.nodes.pop(ref)
                self.states.pop(ref)
                self.observer.tables.pop(ref, None)
                self.semantic_questions.pop(ref, None)
            for _, stale in descendants:
                self.sort_options.pop(stale["step_id"], None)
            if descendants:
                self.trace.setdefault("retractions", []).append(
                    {"replaced": predicted.ref, "requires_rebinding": [r for r, _ in descendants]})

        actual = observed if isinstance(observed, dict) else {primary: observed}
        for port, output in outputs.items():
            ref = output.ref
            self.nodes[ref] = node
            table = actual.get(port)
            if table is None:
                self.states[ref] = output
                self._publish_prediction(node, output, schema_hint, hypotheses.get(port))
                continue
            self.observer.tables[ref] = table
            from ..table_profile import reconcile
            self.states[ref],issues = reconcile(output,table)
            if issues:
                self.trace.setdefault("reconciliations",[]).append(dict(ref=ref,conflicts=issues,affected=[]))
            if port == primary:
                entry = self.trace["steps"].setdefault(sid, {})
                entry["observed_columns"] = list(self.states[ref].fields)
                if output.complete and list(output.fields) != list(getattr(table, "columns", ())):
                    entry["invalidated_prediction"] = list(output.fields)

    @staticmethod
    def _publish_prediction(node, state, schema_hint=None, hypothesis=None):
        port = state.ref.split(".", 1)[1]
        summary = state.summary()
        if hypothesis:
            summary["hypothesis"] = hypothesis
        # Model suggestions may inform the next prompt only. They never enter
        # available_fields, binding_domain, or the observation trigger.
        guess = schema_hint.get(port) if isinstance(schema_hint, dict) else None
        if (not state.complete and isinstance(guess, list) and guess
                and all(isinstance(c, str) for c in guess) and len(set(guess)) == len(guess)):
            summary["unverified_names"] = [c for c in guess if c not in state.fields]
        node["summary_observed"] = False
        node.setdefault("table_summaries", {})[port] = summary
        if port == "out_1":
            node["output_artifact_state"] = {"name": state.ref, "available_fields": list(state.fields),
                                             "state_source": "predicted",
                                             "dtypes": {c: f.dtype for c, f in state.fields.items() if f.dtype}}

    def result(self, ref):
        """Materialize only the result's ancestors, reusing any earlier observations."""
        self._observe(ref, final=True)
        return self.observer.tables[ref]
