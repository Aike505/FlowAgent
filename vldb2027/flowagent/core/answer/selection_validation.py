"""Strict repairs of references to existing cells, without additional model calls."""
import json
import re
from numbers import Real


def parse_object(raw):
    def unique(pairs):
        obj=dict(pairs)
        if len(obj)!=len(pairs):
            raise ValueError("Duplicate binding")
        return obj
    text=raw.lstrip("\ufeff").strip()
    fence=re.fullmatch(r"\x60{3}(?:json)?\s*(.*?)\s*\x60{3}",text,re.S|re.I)
    obj=json.loads(fence[1] if fence else text,object_pairs_hook=unique)
    if not isinstance(obj,dict):
        raise ValueError("Expected a binding object")
    return obj


def prompt_cells(catalog):
    full=json.dumps(catalog,ensure_ascii=False,allow_nan=False)
    if len(full)<24000:
        return full
    # No values are dropped. Relative position is encoded in each cell path.
    return json.dumps({"fields":["id","path","value"],"cells":[
        [c["id"],c["path"],c["value"]] for c in catalog]},ensure_ascii=False,separators=(",",":"),allow_nan=False)


def same_row(catalog,cell,key):
    path=cell["path"]
    matches=[c for c in catalog if len(c["path"])==4 and c["path"][:2]==path[:2]
             and c["path"][3]==path[3] and c["path"][2]==key]
    return matches[0] if len(matches)==1 else None


def rebind(instruction,slots,catalog,selection,origins):
    by_id={c["id"]:c for c in catalog}
    fixed=dict(selection)
    changes={}
    for slot in slots:
        b=fixed[slot.name]
        if not isinstance(b,dict) or "source" not in b or set(b)-{"source","decimals"}:
            raise ValueError("Malformed answer binding")
        ref=b["source"]
        if ref is not None and not isinstance(ref,str):
            raise ValueError("Invalid evidence ID")
        cell=by_id.get(ref)
        if slot.kind!="string" or slot.multiple:
            continue
        target=None
        if ref is None and "strength" in slot.name.lower() and "absolute value" in instruction.lower():
            # Only an already selected, verified off-diagonal coefficient is reusable.
            matches=[by_id.get(v.get("source")) for k,v in selection.items()
                     if "correlation" in k.lower() and "coefficient" in k.lower()
                     and isinstance(v,dict) and isinstance(v.get("source"),str)]
            if len(matches)==1 and matches[0] and matches[0].get("self_pair") is False:
                path=matches[0]["path"]
                chain=(origins or {}).get(path[1]) or []
                if chain and chain[-1]["operator"]=="correlation_matrix":
                    target=matches[0]
        elif cell and len(cell["path"])==4 and isinstance(cell["value"],Real):
            path=cell["path"]
            chain=(origins or {}).get(path[1]) or []
            last=chain[-1] if chain else {}
            params=last.get("parameters",{})
            if isinstance(cell["value"],bool) and last.get("operator")=="numeric_interval_decision" and path[2]==params.get("new_col")==slot.name:
                other=same_row(catalog,cell,"decision")
                labels=[params.get(k) for k in ("false_label","true_label")]
                if (other and all(isinstance(v,str) and v and v in instruction for v in labels)
                        and labels[0]!=labels[1] and other["value"]==labels[int(cell["value"])]):
                    target=other
            elif not isinstance(cell["value"],bool):
                marker=re.search(r"@"+re.escape(slot.name)+r"\[([^\]\n]+)\]",instruction)
                groups=[x["parameters"].get("group_cols") for x in chain if x["operator"]=="groupby_aggregate"]
                if marker and groups and groups[-1]==[marker[1]]:
                    label=same_row(catalog,cell,marker[1])
                    if label and isinstance(label["value"],str):
                        target=label
        if target:
            changes[slot.name]=ref
            fixed[slot.name]={**b,"source":target["id"]}
    return fixed,changes

def group_count(instruction, slot, cell, result, origins):
    """Observe only the cardinality of an existing unique-key terminal, never count a truncated catalogue."""
    if slot.kind!="integer" or not cell or len(cell["path"])!=4 or cell["path"][0]!="execution_result":
        return None
    _,branch,key,_=cell["path"]
    table=result.get(branch)
    chain=(origins or {}).get(branch) or []
    if not chain or not hasattr(table,"columns") or not table.columns.is_unique or key not in table:
        return None
    group=chain[0]
    if (group["operator"]!="groupby_aggregate" or group["parameters"].get("group_cols")!=[key]
            or group["parameters"].get("agg_dict")!={} or not table[key].is_unique or table[key].isna().any()):
        return None
    question=instruction.split("Answer format:")[0]
    if not re.search(r"\b(?:count|how many)\s+(?:unique|distinct)\s+['\"`]?"+re.escape(key)+r"\b",question,re.I):
        return None
    conditions=set(re.findall(r"\bat least\s+(\d+)\b",question,re.I))
    if len(conditions)!=1 or len(chain)<2:
        return None
    threshold=next(iter(conditions))
    if any(t["operator"]!="filter_rows" or not re.fullmatch(r"count\s*>=\s*"+threshold,
            t["parameters"].get("condition","").strip()) for t in chain[1:]):
        return None
    if re.search(r"\b(?:except|exclude|excluding|less than|at most|between|but|and|or)\b",question,re.I):
        return None
    return {"path":["observed_row_count",branch],"value":len(table)}
