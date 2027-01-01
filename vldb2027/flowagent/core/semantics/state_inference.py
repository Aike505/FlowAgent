"""Online part of §4.2. Suggestions are a separate view, never inputs to hard checks."""

from dataclasses import asdict, dataclass
from time import perf_counter

from typing import Literal

from pydantic import Field, SkipValidation, ValidationError

from .contract_knowledge import Knowledge, Record, ask


ONLINE = """FlowAgent state inference
Instantiate the supplied operator knowledge for exactly the bound call, conditional on
success. The parameters already include defaults. Input facts and rule_outputs are
authoritative. Card knowledge and prior hypotheses are fallible. Do not override facts.
Use only bound input versions. Empty keys/grain/order in facts mean no known guarantee.
For each output port return the ordered list of unique column names if inferable, else
null ([] means zero columns). For partial schemas, give only justified individual fields.
For each field give type and symbolic derivation with input identities where available.
Distinguish preserved values, renamed values and new computations. Describe record sources,
selection conditions and possible duplication separately. Use output names for grain,
keys and order. Use null for unknowns. List unresolved facts and the evidence needed.
Respect data-dependent branches. Samples never establish global properties or domain
completeness. Do not predict cell values or use a desired answer to fill gaps."""


class FieldGuess(Record):
    dtype: str | None
    derivation: str | None


class SortKey(Record):
    column: str
    direction: Literal["ascending", "descending"]


class PortGuess(Record):
    columns: list[str] | None
    fields: dict[str, FieldGuess]
    row_lineage: str | None
    grain: list[str] | None
    keys: list[str] | None
    order: list[SortKey] | None
    row_count: int | None = Field(ge=0)
    unresolved: list[str]

    def supplement(self, state):
        """Return only additional information. A contradicted schema taints dependent guesses."""
        if self.columns is not None:
            names = set(self.columns)
            if (len(names) != len(self.columns) or not state.fields.keys() <= names
                    or (state.complete and self.columns != list(state.fields))
                    or not self.fields.keys() <= names):
                raise ValueError("Schema contradicts known columns")
        elif state.complete and not self.fields.keys() <= state.fields.keys():
            raise ValueError("Field outside the complete schema")
        labels = self.columns if self.columns is not None else list(state.fields) if state.complete else None
        if labels is not None:
            refs = (self.keys or []) + (self.grain or []) + [k.column for k in self.order or []]
            if not set(refs) <= set(labels):
                raise ValueError("Property refers to an unavailable column")
        extra = self.model_dump(exclude_none=True)
        if state.complete:
            extra.pop("columns", None)
        for k in ("grain", "keys", "order", "row_count"):
            if getattr(state, k) not in (None, ()):
                extra.pop(k, None)
        for col, info in extra["fields"].items():
            fact = state.fields.get(col)
            if fact and fact.dtype is not None:
                info.pop("dtype", None)
            if fact and (fact.source or fact.operand or fact.operands):
                info.pop("derivation", None)
        extra["fields"] = {k: v for k, v in extra["fields"].items() if v}
        return {k: v for k, v in extra.items() if v not in ({}, []) or k == "columns"}


class Prediction(Record):
    # Validate the port set as a whole, then isolate malformed per-port replies.
    outputs: dict[str, SkipValidation[PortGuess]]


@dataclass
class HybridInference:
    model: object
    knowledge: dict[str, Knowledge]
    source_summaries: dict

    def evidence(self, ref, states, nodes):
        evidence = {"facts": asdict(states[ref])}
        if ref in self.source_summaries:
            evidence["observed_summary"] = self.source_summaries[ref]
        elif ref in nodes:
            producer = nodes[ref]
            summary = producer.get("table_summaries", {}).get(ref.split(".", 1)[1], {})
            if producer.get("summary_observed"):
                evidence["observed_summary"] = summary
            elif summary.get("hypothesis"):
                evidence["prior_hypothesis"] = summary["hypothesis"]
        return evidence

    def infer(self, node, contract, states, nodes, outputs):
        # Do not send unrelated tables, user goals, future plan steps or reference answers.
        inputs = {}
        for binding in node["input_bindings"].values():
            for ref in binding if isinstance(binding, list) else [binding]:
                if ref in inputs:
                    continue
                inputs[ref] = self.evidence(ref, states, nodes)
        card = node.get("operator_card", {})
        interface = {k: card[k] for k in ("description", "input_ports", "parameter_schema", "returns") if k in card}
        payload = {"operator": contract.name, "interface": interface,
                   "knowledge": self.knowledge[contract.name].model_dump(),
                   "bindings": node["input_bindings"], "parameters": contract.effective(node["suggested_params"]),
                   "inputs": inputs, "rule_outputs": {k: asdict(v) for k, v in outputs.items()}}
        start = perf_counter()
        before = self.model.usage_snapshot()
        guesses, errors = {}, {}
        try:
            reply = ask(self.model, ONLINE, payload, Prediction, outputs)
            for port, raw in reply.outputs.items():
                try:
                    guess = PortGuess.model_validate(raw)
                    guesses[port] = guess.supplement(outputs[port])
                except ValidationError:
                    errors[port] = "invalid_prediction"
                except ValueError:
                    errors[port] = "inconsistent_schema"
        except (ValueError, TypeError, TimeoutError, ConnectionError) as exc:
            # ModelClient returns an empty string on provider errors. Never persist raw replies.
            errors["call"] = type(exc).__name__
        usage = self.model.usage_snapshot()
        return {"hypotheses": guesses, "errors": errors, "seconds": perf_counter() - start,
                "usage": {k: v - before.get(k, 0) for k, v in usage.items() if k in
                          ("llm_calls", "input_tokens", "output_tokens", "total_tokens")}}
