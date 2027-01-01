"""Repair the uncommitted call only. Never execute to probe an alternative."""
import json
from time import perf_counter

from .analytical_guidance import READ


def propose(name, params, inputs, states, nodes, refs, terminal):
    ref=inputs.get("df")
    if not isinstance(ref,str) or ref not in states:
        return None
    source=states[ref]
    parent=nodes.get(ref,{})
    previous=parent.get("operator_name")
    if terminal and name==previous=="simple_regression":
        # Absent encoding uses the legacy path, not explicit one-hot preprocessing.
        defaults={"encoding":None,"round_to":None,"missing_policy":"error"}
        if {**defaults,**params}=={**defaults,**parent["suggested_params"]} and params.get("target") not in source.fields:
            return "reuse_model",params,inputs
        # For a repeated fit differing only in presentation/encoding, recover the
        # exact training input, and execute the requested parameters unchanged.
        def fit(p):
            return {k:v for k,v in {**defaults,**p}.items() if k not in ("encoding","round_to")}
        upstream=parent.get("input_bindings",{}).get("df")
        if (params.get("target") and params.get("features") and upstream in states
                and fit(params)==fit(parent["suggested_params"])
                and params["target"] not in source.fields
                and {params["target"],*params["features"]} <= set(states[upstream].fields)):
            return "training_source",params,{"df":upstream}
    col=params.get("new_col")
    if name in {"transform_numeric","flag_outliers","comparison_indicator","numeric_interval_decision"} and isinstance(col,str) and col in source.fields:
        if name=="flag_outliers" and previous=="detect_outliers_zscore":
            return None  # restoring the sample here could change its population
        suffix=1
        while f"{col}_derived_{suffix}" in source.fields:
            suffix+=1
        return "fresh_column",{**params,"new_col":f"{col}_derived_{suffix}"},inputs
    keys=READ.get(name,("col","col2") if name=="hypothesis_test" else ())
    reads={params[k] for k in keys if isinstance(params.get(k),str)}
    if reads and source.complete and not reads <= set(source.fields):
        # Directly extended row-preserving versions only. Never cross filters or groups.
        candidates=[r for r in refs if r in states and reads <= set(states[r].fields)
                    and nodes.get(r,{}).get("operator_name") in {"derive_numeric_column","sum_columns_rowwise"}
                    and nodes[r]["input_bindings"]=={"df":ref}
                    and nodes[r]["suggested_params"].get("new_col") not in source.fields]
        if len(candidates)==1:
            return "same_rows",params,{"df":candidates[0]}
    return None


class Recovery:
    def __init__(self,mode):
        self.mode=mode
        self.events=[]
        self.seen=set()
        self.calls=0

    def begin(self,kind,sid,proposal):
        sig=json.dumps(proposal,sort_keys=True,default=str)
        if self.mode=="F0" or len(self.events)>=2 or sig in self.seen:
            return None
        if kind=="reselect":
            if self.mode!="F2" or self.calls:
                return None
            self.calls+=1
        self.seen.add(sig)
        event=dict(step=sid,kind=kind,before=proposal,accepted=False,extra_calls=int(kind=="reselect"))
        self.events.append(event)
        return event

    def attempt(self,sem,sid,name,params,inputs,refs,terminal,choose,model):
        start=perf_counter()
        change=propose(name,params,inputs,sem.states,sem.nodes,refs,terminal)
        failure=None
        if name=="groupby_aggregate" and params.get("group_cols")==[]:
            failure="Grouping requires nonempty keys. Do not invent groups."
        if name=="hypothesis_test" and params.get("test") in ("pearson","spearman"):
            ref=inputs.get("df")
            s=sem.states.get(ref) if isinstance(ref,str) else None
            if s and s.complete and any(params.get(k) not in s.fields for k in ("col","col2")):
                failure="A paired input is missing. Both columns must occur in the same sample."
        if not change and not failure:
            return name,params,inputs,False
        kind=change[0] if change else "reselect"
        event=self.begin(kind,sid,[name,params,inputs])
        if not event:
            return name,params,inputs,False
        try:
            if change:
                _,params,inputs=change
            else:
                event["reason"]=failure
                before=model.usage_snapshot()["total_tokens"]
                try:
                    alt,p,b=choose(failure)
                finally:
                    event["extra_tokens"]=model.usage_snapshot()["total_tokens"]-before
                if not alt or (alt,p,b)==(name,params,inputs) or not b or any(
                        not isinstance(v,str) or v not in refs for v in b.values()):
                    return name,params,inputs,False
                if name=="hypothesis_test" and (alt!=name or p.get("test")!=params.get("test")):
                    return name,params,inputs,False
                if name=="groupby_aggregate" and (alt=="groupby_aggregate" or b!=inputs):
                    return name,params,inputs,False
                name,params,inputs=alt,p,b
            event.update(after=[name,params,inputs],accepted=True)
            return name,params,inputs,kind=="reuse_model"
        finally:
            event["seconds"]=perf_counter()-start
