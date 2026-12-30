"""Recreate the PARROT library from its pinned official source and reviewed mappings."""
import argparse
import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PACKAGE = "flowagent.library.operator_library.parrot.upstream"
# Model-assisted, source-grounded descriptions and interface mappings, frozen for experiments.
SPECS = json.loads("[[\"filter\",\"FilterOperation\",\"table_query\",\"Filter rows using the original pandas query condition (or its simple comparison fallback).\",[[\"condition\",\"str\",\"Row selection expression using actual column names; use backticks for names containing spaces.\",\"\"]]],[\"groupby\",\"GroupByOperation\",\"table_query\",\"Group rows by columns and aggregate selected columns, retaining group keys as columns.\",[[\"by\",\"list\",\"List of grouping column names.\"],[\"agg\",\"dict\",\"Mapping of input column names to pandas aggregation functions, for example {\\\"sales\\\":\\\"sum\\\"}.\"]]],[\"sort\",\"SortOperation\",\"table_query\",\"Sort rows by one or more columns; this does not select a top-k subset.\",[[\"by\",\"list\",\"Ordered list of sort columns.\"],[\"ascending\",\"list\",\"One boolean per sort column; omission uses all True.\",null]]],[\"pivot\",\"PivotOperation\",\"data_transformation\",\"Build an aggregated pivot table and reset its row index. List-valued index, columns and values use their first element.\",[[\"index\",\"Any\",\"Column name or list whose first column identifies output rows.\"],[\"columns\",\"Any\",\"Column name or list whose first column provides output column labels.\"],[\"values\",\"Any\",\"Column name or list whose first column supplies aggregate values.\"],[\"aggfunc\",\"str\",\"Pandas aggregation function.\",\"mean\"]]],[\"unpivot\",\"StackOperation\",\"data_transformation\",\"Melt selected columns into variable/value rows; the output value column is converted to pandas string dtype.\",[[\"id_vars\",\"list\",\"Identifier columns to retain.\"],[\"value_vars\",\"list\",\"Columns to melt.\"],[\"var_name\",\"str\",\"Name of the variable column.\",\"variable\"],[\"value_name\",\"str\",\"Name of the value column.\",\"value\"]]],[\"explode\",\"ExplodeOperation\",\"data_transformation\",\"Expand a list or string-valued column into rows using the original explode behavior.\",[[\"column\",\"str\",\"Column containing lists or string representations.\"],[\"split_comma\",\"bool\",\"Split comma-delimited strings before expansion; do not enable for list-valued cells.\",false]]],[\"wide_to_long\",\"WidetolongOperation\",\"data_transformation\",\"Reshape repeated column stubs into long format, reset index, and cast stub value columns to string.\",[[\"subnames\",\"list\",\"Repeated column name prefixes (pandas stubnames).\"],[\"i\",\"list\",\"Identifier columns uniquely identifying rows.\"],[\"j\",\"str\",\"Name of the suffix-derived column.\",\"variable\"],[\"sep\",\"str\",\"Separator between stub and suffix.\",\"_\"],[\"suffix\",\"str\",\"Regex matching the suffix.\",\"\\\\d+\"]]],[\"union\",\"UnionOperation\",\"table_query\",\"Concatenate two tables vertically; optionally remove duplicate rows.\",[[\"how\",\"str\",\"Use all to retain rows or distinct to remove duplicate rows.\"]]],[\"join\",\"JoinOperation\",\"table_query\",\"Join two tables on named key columns; the original implementation converts keys to strings if their dtypes differ.\",[[\"left_on\",\"str\",\"Key column in the left table.\"],[\"right_on\",\"str\",\"Key column in the right table.\"],[\"how\",\"str\",\"Pandas merge mode, such as inner, left, right or outer.\",\"inner\"],[\"suffixes\",\"list\",\"Two suffixes for overlapping non-key columns.\",[\"_x\",\"_y\"]]]],[\"transpose\",\"TransposeOperation\",\"data_transformation\",\"Transpose the table using its first column values as new column headers; accepts no parameters.\",[]],[\"dropna\",\"DropNullsOperation\",\"data_transformation\",\"Remove rows containing missing values and reset the index.\",[[\"subset\",\"list\",\"Columns considered when deciding whether to drop rows; omission considers all columns.\",null],[\"how\",\"str\",\"any drops rows with any missing value; all drops rows only when all considered values are missing.\",\"any\"]]],[\"deduplicate\",\"DeduplicateOperation\",\"data_transformation\",\"Remove duplicate rows and reset the index.\",[[\"subset\",\"list\",\"Columns defining duplicate rows; omission uses all columns.\",null],[\"keep\",\"str\",\"Keep the first or last occurrence.\",\"first\"]]],[\"topk\",\"TopKOperation\",\"table_query\",\"Take the first k rows in the existing row order, without sorting.\",[[\"k\",\"int\",\"Positive number of leading rows to retain.\"]]],[\"select\",\"SelectColOperation\",\"table_query\",\"Select the existing columns named in the requested order; the original implementation ignores absent column names.\",[[\"columns\",\"list\",\"Ordered list of column names to retain.\"]]],[\"cast\",\"CastTypeOperation\",\"data_transformation\",\"Convert a single column using the original PARROT coercion rules, including zero fill for failed integer conversions.\",[[\"column\",\"str\",\"Column whose dtype is changed.\"],[\"dtype\",\"str\",\"Target dtype: int, float, str, datetime64, or bool.\"]]],[\"rename\",\"RenameOperation\",\"data_transformation\",\"Rename columns according to an explicit old-to-new name mapping.\",[[\"rename_map\",\"dict\",\"Dictionary mapping existing column names to new string names.\",{}]]]]")


# Reviewed interface metadata for parameters scoped to one of several inputs.
PARAMETER_PORTS = {"join": {"left_on": "left", "right_on": "right"}}


# Reviewed against the 1.3 wrappers. A column reference asks for membership
# when a label is supplied, otherwise for the available column domain.
def _read(port, activation="always"):
    return {"port": port, "property": "column", "activation": activation}


def _scalar(port):
    return {"port": port, "property": "none", "activation": "never"}


READS = {
    "sort": {"by": _read("df"), "ascending": _scalar("df")},
    "topk": {"k": _scalar("df")},
    "deduplicate": {"subset": _read("df", "if_bound"), "keep": _scalar("df")},
    "join": {"left_on": _read("left"), "right_on": _read("right"),
             "how": _scalar(None), "suffixes": _scalar(None)},
}


def extract_operator_info():
    source = (ROOT / "upstream" / "operations.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    classes = {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}
    info = []
    for name, cls, category, description, params in SPECS:
        node = classes[cls]
        info.append(dict(name=name, cls=cls, category=category, description=description,
                         params=params, source=ast.get_source_segment(source, node)))
    assert len(info) == 16
    return info


def generate_operator_card(info, model=None):
    from flowagent.core.semantics.operator_contract import EFFECTS

    name, category = info["name"], info["category"]
    multi = name in {"join", "union"}
    ports = ["left", "right"] if multi else ["df"]
    parameters = []
    for param, kind, description, *default in info["params"]:
        parameters.append(dict(name=param, type=kind, description=description,
                               optional=bool(default), **({"default": default[0]} if default else {})))
    card = dict(expose=True, physical_category=category, physical_operator=name,
                category=category, input_type="multi_dataframe" if multi else "dataframe",
                output_type="dataframe", stage_role="both", description=info["description"],
                card_version="1.3",
                input_ports=[dict(name=p, data_type="pd.DataFrame", required=True,
                                  description=f"{p} input table." if multi else "Input table.") for p in ports],
                parameters=parameters,
                returns={"output_ports": [{"portId": "out_1", "dataType": "pd.DataFrame",
                                          "description": "Transformed result table."}]})
    if model is not None:
        prompt = ("Describe only the existing operator and each parameter based on the original source. "
                  "Do not add functionality. Return JSON with description and parameter_descriptions "
                  "(object keyed by parameter name).\n" + info["source"] + "\n" + json.dumps(card))
        response = json.loads(model.call(prompt).strip())
        card["description"] = response["description"]
        for param in parameters:
            param["description"] = response["parameter_descriptions"][param["name"]]
    if name in PARAMETER_PORTS:
        card["parameter_ports"] = dict(PARAMETER_PORTS[name])
    if name in READS:
        card["column_reads"] = {"version": "1.3", "parameters": READS[name]}
    if name in EFFECTS:
        card["effects"] = EFFECTS[name]
    return card


def generate_operator_code(info, model=None):
    name, cls = info["name"], info["cls"]
    multi = name in {"join", "union"}
    ports = ["left", "right"] if multi else ["df"]
    signature = ports + [p[0] + ("=" + repr(p[3]) if len(p) == 4 else "") for p in info["params"]]
    entries = ", ".join(repr(p[0]) + ": " + p[0] for p in info["params"])
    code = (f"from {PACKAGE}.operations import {cls}\n\n\n"
            f"def execute({', '.join(signature)}):\n    params = {{{entries}}}\n")
    if name == "sort":
        code += '    if ascending is None:\n        params.pop("ascending")\n'
    if name == "join":
        code += "    params.update(left_table=left, right_table=right)\n"
    table = "[left, right]" if multi else "df"
    code += f'    return {{"out_1": {cls}(params=params, table={table}, validate=True).transform()}}\n'
    if model is not None:
        prompt = ("Adapt only the execution interface. Preserve the existing upstream class, parameters, "
                  "validation, defaults, table binding and out_1 return. Return raw Python only; "
                  "do not change the implementation.\n" + info["source"] + "\n" + code)
        proposed = model.call(prompt).strip()
        if ast.dump(ast.parse(proposed)) != ast.dump(ast.parse(code)):
            raise ValueError(f"{name}: model changed the reviewed wrapper")
        code = proposed + "\n"
    return code


def register_operator_library(entries):
    groups = {
        "table_query": dict(description="Filter, select, group, order, join and union tables.",
                            keywords=["filter", "select", "aggregate", "sort", "join", "union"],
                            supported_operators=[]),
        "data_transformation": dict(description="Clean, reshape, rename and cast tables.",
                                    keywords=["clean", "reshape", "pivot", "cast", "rename"],
                                    supported_operators=[]),
    }
    operators = {}
    for name, card, code in entries:
        folder = ROOT / card["physical_category"] / "operators"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{name}.py").write_text(code, encoding="utf-8")
        operators[name] = card
        groups[card["category"]]["supported_operators"].append(name)
    # JSON is valid YAML; use the existing loader and its normal retrieval index.
    (ROOT / "registry.yaml").write_text(json.dumps(dict(version="parrot", capability_groups=groups,
                                                       operators=operators), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llm", action="store_true", help="Re-run optional model-assisted migration using local API configuration")
    args = parser.parse_args()
    model = None
    if args.llm:
        from flowagent.utils.llm_caller import ModelClient
        model = ModelClient()
    entries = [(info["name"], generate_operator_card(info, model), generate_operator_code(info, model))
               for info in extract_operator_info()]
    register_operator_library(entries)
