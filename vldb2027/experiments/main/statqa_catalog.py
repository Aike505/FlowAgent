"""StatQA's public method catalogue is a selection vocabulary, never an executable library."""
from hashlib import sha256
import json
import re
import time

from flowagent.core.table_summary import input_context
from flowagent.core.table_statistics import get_statistical_knowledge


def catalog(path, classification):
    raw=path.read_bytes().replace(b"\r\n",b"\n")
    source=json.loads(raw)
    official={label.strip():[n.strip() for n in names.strip(" ;.").split(",")]
              for line in classification.splitlines() if line.strip()
              for label,_,names in [line.partition(":")]}
    cards={}
    for record in source["methods"]:
        name=record["canonical_name"]
        family=record["category"]
        if name in cards or record["execution_mode"]!="selection_only" or name not in official[family]:
            raise ValueError("Incompatible StatQA catalogue")
        # The planner and retriever see only official names and families, even with K on.
        cards[name]={"card":{"name":name,"category":family,"description":name+" ("+family+")"}}
    if len(cards)!=27 or set(cards)!={m for names in official.values() for m in names}:
        raise ValueError("Incomplete method vocabulary")
    return cards,sha256(raw).hexdigest()


def selection_prompt(question, metadata, available, context, knowledge):
    return ("StatQA method selection only. Return a JSON object with columns and methods, both arrays of "
            "exact strings. No computation, markdown or extra fields. Use original headers, including spaces. "
            "List all applicable alternatives for the requested objective, including multiple tests when eligible. "
            "Do not include related statistics for other objectives. Only use the listed method names. "
            "Do not treat missing information as observed.\nQuestion: "+question+
            "\nPublic column metadata: "+json.dumps(metadata,ensure_ascii=False)+
            "\nAllowed methods: "+json.dumps(available,ensure_ascii=False)+
            "\nTable: "+context+("\nSelection knowledge: "+knowledge if knowledge else ""))


def select(model, task, step, schema, table, available, *, knowledge, observed, family=None):
    start=time.perf_counter()
    context=input_context(step,schema,[],statistics=observed,tables={"contract.table":table})
    seconds=time.perf_counter()-start
    rule=get_statistical_knowledge(step["statistical_task"]) if knowledge else ""
    prompt=selection_prompt(task.metadata["question"],task.metadata["column_metadata"],available,context,rule)
    if family:
        prompt+="\nInferred family: "+family+". Assess each listed method individually. Return only the requested target, not other summaries or tests. Use a control or stratum only when explicitly asked."
        if knowledge:
            prompt+=" Compare observed evidence with every applicable prerequisite, including strict inequalities. Exclude failed conditions."
    raw=model.call(prompt).strip()
    match=re.fullmatch(r"```(?:json)?\s*(.*?)\s*```",raw,re.S)
    item=json.loads(match[1] if match else raw)
    if (not isinstance(item,dict) or set(item)!={"columns","methods"} or
        any(not isinstance(v,list) or not v or any(not isinstance(x,str) or not x.strip() for x in v)
            or len(set(v))!=len(v) for v in item.values()) or
        not set(item["methods"])<=set(available) or not set(item["columns"])<=set(table.columns)):
        raise ValueError("Invalid selection or outside public domain")
    return item,seconds,dict(knowledge=bool(rule),observed=observed,
        prompt_sha256=sha256(prompt.encode()).hexdigest(),context_sha256=sha256(context.encode()).hexdigest())
