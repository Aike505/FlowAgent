"""Bind public output types to executed cells. Never fill a missing measurement."""
from dataclasses import dataclass, asdict
from numbers import Real
import re

from .evidence_answer import declared_precisions, render_evidence_selection


@dataclass(frozen=True)
class Slot:
    name: str
    kind: str
    precision: int | None
    unit: str | None
    multiple: bool


def specifications(instruction, names):
    fmt = re.split(r"Answer format\s*:",instruction,flags=re.I)[-1]
    digits = declared_precisions(instruction,names)
    for name in names:
        tag = re.search(r"@"+re.escape(name)+r"\[([^\]\n]*)\]",fmt)
        marker = tag[1].strip() if tag else ""
        definition = re.search(r"""["']"""+re.escape(marker)+r"""["']\s*(?:is|denotes|:)\s*([^.\n;]*)""",fmt,re.I) if marker else None
        text = definition[1] if definition else fmt if len(names)==1 else ""
        kind = "unknown"
        for pattern,t in [(r"\b(?:bool|boolean)\b","boolean"),(r"\bintegers?\b","integer"),
                          (r"\b(?:float|numbers?(?! of\b)|numeric value)\b","number"),(r"\bstrings?\b","string")]:
            if re.search(pattern,text,re.I):
                kind = t
                break
        multiple = bool(re.search(r"\.\.\.|(?:^|_)list(?:_|$)",marker,re.I)
                        or re.search(r"\blist of\b",text,re.I))
        unit = "percent" if re.search(r"\b(?:percent|percentage)\b",text,re.I) else None
        local = declared_precisions(marker,(name,)).get(name)
        yield Slot(name,kind,local if local is not None else digits.get(name),unit,multiple)


def _label(slot, fmt, instruction, cell, selected):
    raw = cell["value"]
    if slot.kind=="boolean":
        lookup = {"true":True,"yes":True,"false":False,"no":False}
        if str(raw).strip().lower() not in lookup:
            raise ValueError("No boolean evidence for slot")
        flag = lookup[str(raw).strip().lower()]
        return (str(flag) if "True" in fmt and "False" in fmt else flag), "boolean"
    if slot.kind=="string" and isinstance(raw,bool):
        raise ValueError("Boolean cannot replace requested text")
    if slot.kind=="string" and isinstance(raw,Real) and not isinstance(raw,bool):
        # Only a public, explicit threshold and a separately bound p-value authorize a label.
        limits = set(re.findall(r"\bp[- ]?value is less than (0\.\d+)",instruction,re.I))
        if (len(limits)==1 and re.search(r"""["']significant["']\s+or\s+["']not significant["']""",fmt,re.I)
                and cell.get("column","").lower().replace("_","")=="pvalue"
                and selected.count(cell["id"])>1 and 0<=raw<=1):
            threshold=float(next(iter(limits)))
            return ("significant" if raw<threshold else "not significant"), f"p < {threshold}"
        # Interpret an explicit three-way scale only for a reused, executed coefficient.
        scale = re.search(
            r"(\w+) if the absolute value of (?:r|the coefficient) is greater than or equal to (0\.\d+),\s*"
            r"(\w+) if it is between (0\.\d+) and (0\.\d+),?\s+and (\w+) if it is less than (0\.\d+)",
            instruction,re.I)
        if (scale and selected.count(cell["id"])>1 and -1<=raw<=1 and "correlation" in instruction.lower()
                and all(scale[k] in fmt for k in (1,3,6))):
            high,low=float(scale[2]),float(scale[4])
            if high==float(scale[5]) and low==float(scale[7]) and low<high:
                return scale[1 if abs(raw)>=high else 6 if abs(raw)<low else 3], f"absolute thresholds {low},{high}"
        raise ValueError("Numeric evidence cannot replace a requested text label")
    if slot.kind in ("number","integer"):
        if not isinstance(raw,Real) or isinstance(raw,bool):
            raise ValueError("Missing numeric evidence")
        if slot.kind=="integer":
            if not float(raw).is_integer():
                raise ValueError("Nonintegral evidence for integer slot")
            return int(raw),"integer"
    return raw,"identity"


def _column(catalog,cell,origins):
    path=cell["path"]
    if len(path)!=4 or path[0]!="execution_result":
        raise ValueError("List requires a tabular result")
    chain=(origins or {}).get(path[1]) or []
    if not chain or chain[-1]["operator"] not in {
        "filter_rows","filter_outliers_iqr","detect_outliers_zscore","select_columns",
        "distinct_rows","sort_by","top_k","select_ordered_window"}:
        raise ValueError("Unverified collection scope")
    return [c for c in catalog if c["path"][:3]==path[:3] and len(c["path"])==4]


def decode_declared_boolean(slot, cell, origins):
    """Invert an explicit, injective terminal label mapping only for its own column."""
    path=cell.get("path",())
    if not isinstance(cell.get("value"),str) or slot.kind!="boolean" or len(path)!=4 or path[0]!="execution_result" or path[2]!=slot.name:
        return cell
    chain=(origins or {}).get(path[1]) or []
    if not chain:
        return cell
    last=chain[-1]
    p=last.get("parameters",{})
    if last.get("operator")=="hypothesis_test" and path[2]=="is_normal":
        yes,no=p.get("normal_label","yes"),p.get("abnormal_label","no")
    elif last.get("operator")=="numeric_interval_decision" and path[2]=="decision":
        yes,no=p.get("true_label","Normal"),p.get("false_label","Not Normal")
    else:
        return cell
    if not all(isinstance(v,str) and v.strip() for v in (yes,no)) or yes==no:
        raise ValueError("Ambiguous terminal labels")
    if cell["value"] not in (yes,no):
        raise ValueError("Unrecognized terminal label")
    return {**cell,"value":cell["value"]==yes}


def render_slots(instruction,names,catalog,selection,origins):
    if not isinstance(selection,dict) or set(selection)!=set(names) or not names or len(set(names))!=len(names):
        raise ValueError("Answer extraction must bind every declared output exactly once")
    by_id={c["id"]:c for c in catalog}
    if len(by_id)!=len(catalog):
        raise ValueError("Duplicate cell ID")
    fmt=instruction.split("Answer format:")[-1]
    from .selection_validation import rebind
    specs=list(specifications(instruction,names))
    selection,changes=rebind(instruction,specs,catalog,selection,origins)
    selected=[v.get("source") for v in selection.values() if isinstance(v,dict)]
    lines,trace=[],{}
    prior_rows=None
    for slot in specs:
        b=selection[slot.name]
        if not isinstance(b,dict) or set(b)-{"source","decimals"} or not isinstance(b.get("source"),str) or b["source"] not in by_id:
            raise ValueError(f"Unknown answer evidence source for {slot.name}")
        cell=by_id[b["source"]]
        cells=_column(catalog,cell,origins) if slot.multiple else [cell]
        if slot.multiple:
            rows=[(c["path"][1],c["path"][-1]) for c in cells]
            if prior_rows is not None and prior_rows!=rows:
                raise ValueError("Misaligned list evidence")
            prior_rows=rows
        refs,parts=[],[]
        for c in cells:
            decoded=decode_declared_boolean(slot,c,origins)
            value,rule=_label(slot,fmt,instruction,decoded,selected)
            if decoded is not c:
                rule="terminal label mapping"
            precision=slot.precision if isinstance(value,Real) and not isinstance(value,bool) and slot.kind!="integer" else None
            if slot.unit=="percent" and len(c["path"])==4:
                chain=(origins or {}).get(c["path"][1]) or []
                last=chain[-1] if chain else {}
                p=last.get("parameters",{})
                if (last.get("operator") in ("partition_measure","lagged_change")
                        and p.get("new_col")==c["path"][2] and p.get("mode") in ("fraction","share")
                        and isinstance(value,Real) and not isinstance(value,bool)):
                    value,rule=value*100,"explicit fraction to percent"
            rendered=render_evidence_selection((slot.name,),[{**c,"value":value}],
                        {slot.name:{"source":c["id"],"decimals":precision}})
            part=rendered.split("[",1)[1][:-1]
            if not part.strip() or (slot.multiple and "," in part):
                raise ValueError("Empty or ambiguous evidence")
            refs.append(dict(id=c["id"],path=c["path"],rule=rule,decimals=precision))
            parts.append(part)
        separator = ", " if slot.multiple and all(isinstance(x["value"],str) for x in cells) and "..." not in fmt else ","
        lines.append(f"@{slot.name}[{separator.join(parts)}]")
        trace[slot.name]={**asdict(slot),"references":refs}
        if slot.name in changes:
            trace[slot.name]["original_source"]=changes[slot.name]
    return "\n".join(lines),trace
