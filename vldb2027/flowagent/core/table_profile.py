"""Input-only profiling. No fitted statistic, test result or target aggregation is computed."""
from dataclasses import dataclass
from time import perf_counter
import re

import pandas as pd

from .semantics.table_state import TableState


def read_frame(source):
    return pd.read_csv(source)


def logical_hint(label, series):
    words = re.findall(r"[a-z]+",str(label).lower())
    if "id" in words or "identifier" in words:
        return "identifier"
    if "year" in words:
        return "year"
    if "code" in words or isinstance(series.dtype, pd.CategoricalDtype):
        return "category"
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    if pd.api.types.is_numeric_dtype(series):
        return "measure"
    values = [str(x).strip() for x in series.iloc[:64].dropna() if str(x).strip()]
    if not values:
        return "unknown"
    patterns = {
        "percentage":r"[+-]?\d+(?:\.\d+)?\s*%",
        "currency":r"(?:[$€£¥]|USD|EUR|CNY)\s*[+-]?[\d,.]+",
        "datetime":r"\d{4}[-/]\d{1,2}[-/]\d{1,2}(?:[ T].+)?",
        "formatted_number":r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?",
        "unit_value":r"[+-]?\d+(?:\.\d+)?\s*[a-zA-Z]{1,8}",
        "boolean":r"true|false",
    }
    guesses={next((k for k,p in patterns.items() if re.fullmatch(p,v,re.I)), "unknown") for v in values}
    return next(iter(guesses)) if len(guesses)==1 else "mixed"


@dataclass(frozen=True)
class TableProfile:
    state: TableState
    summary: dict
    metrics: dict

    @classmethod
    def build(cls,frame,name,*,extended=False):
        from .table_summary import get_table_summary
        start=perf_counter()
        summary=get_table_summary(frame,name)
        ref=f"contract.{name}"
        state=TableState.from_summary(ref,summary)
        summary.update(table_ref=ref,version=ref,scope="input",profile_source="observed")
        mid=perf_counter()
        # Optional diagnostics describe representation, never a target metric.
        if extended:
            for i,col in enumerate(summary["columns"][:32]):
                sample=frame.iloc[:256,i].dropna()
                if not len(sample):
                    continue
                kinds=sorted({type(x).__name__ for x in sample})
                blanks=any(isinstance(x,str) and not x.strip() for x in sample)
                col["statistics"]={"representation":kinds[:4],"blank_present":blanks,
                                   "scope":"prefix_256" if len(frame)>256 else "full_input"}
        return cls(state,summary,dict(input_profile_time=mid-start,profile_tokens=None,
                   statistics_time=perf_counter()-mid if extended else 0.,statistics_tokens=None,
                   profile_limited=summary["profile_limited"],extended_statistics=extended))

    def planning(self):
        from .table_summary import planning_schema
        return planning_schema(self.summary,self.state.ref)

    def prompt(self):
        from .table_summary import serialize_table_summary
        return serialize_table_summary(self.summary)


def reconcile(predicted, value):
    """Invalidate unsupported facts at a port before downstream recomputation."""
    from .semantics.table_state import TerminalState
    issues=[]
    if isinstance(predicted,TerminalState):
        if type(value).__name__!=predicted.kind:
            issues.append("kind")
    elif isinstance(value,pd.DataFrame):
        if predicted.complete and list(predicted.fields)!=list(value.columns):
            issues.append("schema")
        if not predicted.fields.keys() <= set(value.columns):
            issues.append("missing_field")
        if predicted.row_count not in (None,len(value)):
            issues.append("rows")
        for c,t in value.dtypes.items():
            f=predicted.fields.get(c)
            if f and f.dtype and f.dtype!=str(t):
                issues.append("dtype:"+str(c))
    elif predicted.complete:
        issues.append("kind")
    if issues and isinstance(value,pd.DataFrame):
        return TableState(predicted.ref,{},False).observe(value),issues
    if not isinstance(value,pd.DataFrame) and (issues or not isinstance(predicted,TerminalState)):
        return TerminalState(predicted.ref,type(value).__name__,(),observed=True),issues
    return predicted.observe(value),issues
