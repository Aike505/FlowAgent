"""PARROT 1.3 已核对的物理实现与效果。接口和默认值来自卡片。"""

from dataclasses import dataclass, field


# Also used by the card generator. Aliases share the physical implementation.
EFFECTS = {
    "groupby": "grouped_aggregate_v1", "rename": "rename_v1",
    "select": "projection_v1", "sort": "order_v1", "topk": "head_v1",
    "filter": "filter_v1", "dropna": "subset_v1", "deduplicate": "subset_v1",
    "pivot": "pivot_v1", "unpivot": "melt_v1", "cast": "rewrite_v1",
    "join": "match_v1", "union": "append_v1",
}


@dataclass(frozen=True)
class ColumnRead:
    parameter: str
    port: str | None
    property: str
    activation: str


def validated_reads(card, schema):
    """Require exhaustive, version-matched declarations. Bad metadata cannot veto a call."""
    spec = card.get("column_reads")
    version = card.get("card_version")
    if not version or not isinstance(spec, dict) or spec.get("version") != version:
        return None
    rules = spec.get("parameters")
    if not isinstance(rules, dict) or set(rules) != {p["name"] for p in schema}:
        return None
    ports = {p["name"] for p in card.get("input_ports", [])}
    result = []
    for parameter, rule in rules.items():
        if not isinstance(rule, dict) or set(rule) != {"port", "property", "activation"}:
            return None
        read = ColumnRead(parameter, **rule)
        if (read.property, read.activation) not in (
                ("none", "never"), ("column", "always"), ("column", "if_bound")):
            return None
        if read.port is not None or read.property == "column":
            if not isinstance(read.port, str) or read.port not in ports:
                return None
        if card.get("parameter_ports", {}).get(parameter, read.port) != read.port:
            return None
        result.append(read)
    return tuple(result)


@dataclass(frozen=True)
class OperatorContract:
    name: str
    effect: str | None
    outputs: tuple[str, ...]
    card_version: str
    physical_operator: str
    required_ports: tuple[str, ...]
    required_parameters: tuple[str, ...]
    defaults: dict = field(default_factory=dict)
    column_reads: tuple[ColumnRead, ...] | None = None

    @classmethod
    def from_card(cls, card):
        name = card["name"]
        effect = card.get("effects")
        version = str(card.get("card_version") or "1.3-normalized")
        physical = str(card.get("physical_operator") or name)
        if effect is not None and (version.split("-", 1)[0] != "1.3" or EFFECTS.get(physical) != effect):
            raise ValueError(f"{name}: unsupported contract {(version, physical, effect)!r}")
        ports = tuple(str(p["name"]) for p in card.get("input_ports", []) if p.get("required", True))
        schema = [p for p in card.get("parameter_schema", card.get("parameters", []))
                  if isinstance(p, dict) and not p.get("internal")]
        parameters = tuple(p["name"] for p in schema if not p.get("optional") and "default" not in p)
        defaults = {p["name"]: p["default"] for p in schema if "default" in p}
        outputs = tuple(str(p["portId"]) for p in card.get("returns", {}).get("output_ports", []))
        if not outputs or len(outputs) != len(set(outputs)):
            raise ValueError(f"{name}: output ports must be nonempty and unique")
        return cls(name, effect, outputs, version, physical, ports, parameters, defaults,
                   validated_reads(card, schema))

    def effective(self, parameters):
        """Explicit None is an argument too. Do not mutate the proposal or the card."""
        return {**self.defaults, **parameters}

    def applicable(self, inputs, parameters):
        """Interface check. Each fact has its own additional conditions in the transfer."""
        return (all(inputs.get(key) is not None for key in self.required_ports)
                and all(key in parameters for key in self.required_parameters))
