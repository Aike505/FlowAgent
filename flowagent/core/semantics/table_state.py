"""单个表版本的可靠事实。模型猜测只进入摘要提示，不进入 fields。"""

from dataclasses import asdict, dataclass, replace


@dataclass(frozen=True)
class Field:
    identity: str
    source: str | None = None
    aggregation: str | None = None
    group: tuple[str, ...] = ()
    population: tuple[str, ...] = ()
    dtype: str | None = None
    null_policy: str | None = None
    operand: str | None = None
    # Multiple operands, in input order. They need not denote the same source.
    operands: tuple[str, ...] = ()


@dataclass(frozen=True)
class Ordering:
    field: Field
    ascending: bool
    step: int
    ties: str = "unspecified"
    nulls: str = "operator_default"


@dataclass(frozen=True)
class RowLineage:
    """One edge. The producing call holds predicates, matching keys and other arguments."""
    parents: tuple[str, ...]
    relation: str  # preserve, subset, reorder, group, expand, match, append, distinct


@dataclass(frozen=True)
class TableState:
    ref: str
    fields: dict[str, Field]
    complete: bool = True
    grain: tuple[str, ...] = ()
    keys: tuple[str, ...] = ()
    rows: tuple[str, ...] = ()  # reference to the last change of population
    order: tuple[Ordering, ...] = ()
    selected_by: tuple[Ordering, ...] = ()
    observed: bool = False
    lineage: RowLineage | None = None
    row_count: int | None = None
    # A partial set of unique flat labels is distinct from an unsupported axis.
    flat: bool = True

    @classmethod
    def input(cls, ref, columns, dtypes=None, row_count=None):
        fields = {c: Field(f"{ref}.{c}", f"{ref}.{c}", dtype=(dtypes or {}).get(c)) for c in columns}
        flat = len(fields) == len(columns) and all(isinstance(c, str) for c in columns)
        return cls(ref, fields if flat else {}, flat, row_count=row_count, flat=flat)

    def observe(self, table):
        """Only full execution supplies shape and dtypes. Never infer expressions from names."""
        if not table.columns.is_unique or not all(isinstance(c, str) for c in table.columns):
            return TableState(self.ref, {}, False, observed=True, row_count=len(table), flat=False)
        actual = list(table.columns)
        conflict = ((self.complete and actual != list(self.fields))
                    or not self.fields.keys() <= set(actual)
                    or self.row_count not in (None, len(table)))
        base = TableState(self.ref, {}) if conflict else self
        fields = {c: replace(base.fields.get(c, Field(f"{self.ref}.{c}")), dtype=str(dtype))
                  for c, dtype in table.dtypes.items()}
        return replace(base, fields=fields, complete=True, observed=True, flat=True, row_count=len(table))

    def semantic_view(self):
        """Guide sees operands and population changes. Empty properties mean unknown."""
        derived = {c: {k: v for k, v in asdict(f).items() if v not in (None, ())}
                   for c, f in self.fields.items()
                   if f.aggregation or f.operand or f.operands or f.identity != f"{self.ref}.{c}"}
        view = {"derived": derived, "grain": self.grain, "order": [asdict(k) for k in self.order]}
        if self.lineage and self.rows == (self.ref,):
            view["row_lineage"] = asdict(self.lineage)
        return view

    def summary(self):
        """A compact pre-execution view. Omitted columns on a partial port are unresolved."""
        return {"table_name": self.ref, "shape": [self.row_count, len(self.fields) if self.complete else None],
                "columns": [{"name": c, "dtype": f.dtype} for c, f in self.fields.items()],
                "schema_known": self.complete}
