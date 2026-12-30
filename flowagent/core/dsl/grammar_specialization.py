"""
从召回的算子卡片构建候选文法 G，并预测和校验局部文法 Ghat。
关键要素：固定 G0、具名算子签名、产生式选择、LALR 和独立数据上下文。
文法预测仅选择已有规则；另提供特化文法引导的直接 DSL 调用生成。
"""

import json
import re
from pathlib import Path
from uuid import uuid4

from lark import Lark
from lark.exceptions import LarkError

from flowagent.core.dsl.grammar import DSL_GRAMMAR

GRAMMAR_DIR = Path(__file__).with_name("grammar")
BASE_OP = 'op: "op" IDENTIFIER "(" [arg_list] ")"'


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def _terminal(text):
    return _json(text)


def _signature(card):
    """Use normalized cards; input ports and parameters are separate."""
    ports = {
        p["name"]: {"rule": "data_ref", "required": p.get("required", True)}
        for p in card.get("input_ports", [])
    }
    params = {}
    for p in card.get("parameter_schema", card.get("parameters", [])):
        if p.get("internal") or p["name"] in ports:
            continue
        kind = str(p.get("type", "Any")).lower()
        rule = {"str": "STRING", "int": "GRAMMAR_INT", "float": "NUMBER",
                "bool": "grammar_bool", "list": "list", "dict": "object"}.get(kind, "value")
        if kind == "dict":
            rule = {"string": "string_map", "string_or_string_list": "string_or_list_map"}.get(
                p.get("value_type"), rule
            )
        spec = {"rule": rule, "required": p.get("required", not p.get("optional", "default" in p))}
        values = p.get("allowed_values")
        # Only explicit scalar enumerations describe the entire parameter value.
        if kind in {"str", "int", "float", "bool"} and values and all(
            v is None or type(v) in (str, int, float, bool) for v in values
        ):
            spec["enum"] = list(values)
        elif rule != "value" and (p.get("nullable") or ("default" in p and p["default"] is None)):
            spec["rule"] = f'({rule} | "null")'
        params[p["name"]] = spec
    return {"ports": ports, "parameters": params}


def _rules(signatures, selection, sort_choices=()):
    """Expose literal operator names directly; retain separate argument rules."""
    calls, rules = [], []
    for name in selection["operators"]:
        if name == "sort" and sort_choices:
            calls.append('"sort" "(" sort_binding ")"')
            rules.append("sort_binding: " + "\n    | ".join(sort_choices))
            continue
        sig = signatures[name]
        args = {**sig["ports"], **sig["parameters"]}
        arg_rule = f"args_{name}"
        body = f"[{arg_rule} (\",\" {arg_rule})*]" if args else ""
        calls.append(f'{_terminal(name)} "(" {body} ")"')
        alternatives = []
        for key, spec in args.items():
            rule = spec["rule"]
            if "enum" in spec:
                values = selection["enum_values"].get(f"{name}.{key}", spec["enum"])
                rule = "(" + " | ".join(_terminal(_json(v)) for v in values) + ")"
            alternatives.append(f'{_terminal(key)} "=" {rule}')
        if alternatives:
            rules.append(f"{arg_rule}: " + " | ".join(alternatives))
    return ["operator_call: " + "\n    | ".join(calls), *rules]


def _materialize(signatures, selection, sort_choices=()):
    op_rule = 'op: "op" operator_call'
    grammar = DSL_GRAMMAR.replace(BASE_OP, op_rule, 1)
    if grammar == DSL_GRAMMAR:
        raise ValueError("G0 operator production not found")
    return grammar + "\n" + "\n".join(_rules(signatures, selection, sort_choices)) + """
data_ref: IDENTIFIER | qualified_ref
grammar_bool: "true" | "false"
string_map: "{" [string_pair ("," string_pair)*] "}"
string_pair: object_key ":" STRING
string_or_list_map: "{" [string_or_list_pair ("," string_or_list_pair)*] "}"
string_or_list_pair: object_key ":" (STRING | string_list)
string_list: "[" STRING ("," STRING)* "]"
GRAMMAR_INT: /[+-]?[0-9]+/
"""


def _parser(grammar):
    return Lark(grammar, start=["start", "op", "op_stmt"], parser="lalr")


def build_candidate_grammar(candidate_names, registry):
    """Construct G from retrieved, registered cards, not from model-generated definitions."""
    names = list(dict.fromkeys(candidate_names))
    if not names or any(name not in registry or not re.fullmatch(r"[a-z][a-z0-9_]*", name)
                        for name in names):
        raise ValueError("Candidate operators must be nonempty registered DSL identifiers")
    cards = {name: registry[name].get("card", registry[name]) for name in names}
    signatures = {name: _signature(card) for name, card in cards.items()}
    selection = {"operators": names, "enum_values": {}}
    grammar = _materialize(signatures, selection)
    _parser(grammar)
    return {"grammar": grammar, "selection": selection, "signatures": signatures, "cards": cards}


def validate_grammar(candidate, prediction):
    """Validate selected alternatives against G, then compile the closed local grammar."""
    if not isinstance(prediction, dict) or set(prediction) - {"operators", "enum_values"}:
        raise ValueError("Prediction must contain operators and optional enum_values")
    names = prediction.get("operators")
    if (not isinstance(names, list) or not names or
            any(not isinstance(n, str) or n not in candidate["signatures"] for n in names)):
        raise ValueError("Local grammar contains unknown operators or is empty")
    if len(names) != len(set(names)):
        raise ValueError("Duplicate operator alternatives")
    enums = prediction.get("enum_values", {})
    if not isinstance(enums, dict):
        raise ValueError("enum_values must be an object")
    for key, values in enums.items():
        name, sep, parameter = key.partition(".")
        spec = candidate["signatures"].get(name, {}).get("parameters", {}).get(parameter, {})
        if not sep or name not in names or "enum" not in spec:
            raise ValueError(f"Unknown local enum rule: {key}")
        allowed = {_json(v) for v in spec["enum"]}
        if (not isinstance(values, list) or not values or
                any(_json(v) not in allowed for v in values)):
            raise ValueError(f"Invalid enum alternatives: {key}")
        if len({_json(v) for v in values}) != len(values):
            raise ValueError(f"Duplicate enum alternatives: {key}")
    selection = {"operators": [n for n in candidate["selection"]["operators"] if n in names],
                 "enum_values": enums}
    grammar = _materialize(candidate["signatures"], selection)
    _parser(grammar)
    return {"grammar": grammar, "selection": selection,
            "signatures": {n: candidate["signatures"][n] for n in selection["operators"]}}


def predict_local_grammar(candidate, question, data_context, model, output_dir=None):
    """Predict a subset of alternatives and save G, Ghat and validation evidence."""
    folder = Path(output_dir) if output_dir else GRAMMAR_DIR / "generated" / uuid4().hex
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "candidate.lark").write_text(candidate["grammar"], encoding="utf-8")
    prompt = (
        "FlowDSL 文法特化：根据当前分析目标与数据上下文，从 G 中选择必要的算子产生式。"
        "保留可能需要的候选，不虚构规则，不绑定列名，不生成工作流。"
        "仅返回 JSON：{\"operators\":[\"候选算子名\"],\"enum_values\":{}}。"
        "只有候选签名显式给出 enum 时，才可用 operator.parameter 为键选择其已有值；"
        "不确定时保留全部值。\n"
        + "分析目标：\n" + question + "\n候选文法 G：\n" + candidate["grammar"]
        + "\n算子卡片：\n" + _json(candidate["cards"])
        + "\n数据上下文（不是文法）：\n" + data_context
    )
    raw = model.call(prompt)
    (folder / "prediction.txt").write_text(raw, encoding="utf-8")
    try:
        cleaned = raw.strip()
        if cleaned.startswith("```json") and cleaned.endswith("```"):
            cleaned = cleaned[7:-3].strip()
        local = validate_grammar(candidate, json.loads(cleaned))
    except (ValueError, TypeError, LarkError) as exc:
        (folder / "validation.json").write_text(_json({"status": "failed", "error": str(exc)}),
                                                encoding="utf-8")
        raise
    (folder / "specialized.lark").write_text(local["grammar"], encoding="utf-8")
    (folder / "validation.json").write_text(
        _json({"status": "pass", **local["selection"]}), encoding="utf-8")
    return {**local, "directory": str(folder)}


def _validate_call(local, call):
    """Check named arguments including required fields and duplicate keys via the G0 AST."""
    from flowagent.core.execution.ast_builder import ASTBuilder

    _parser(local["grammar"]).parse(call, start="op")
    ast = Lark(DSL_GRAMMAR, start="op", parser="lalr", transformer=ASTBuilder()).parse(call)
    sig = local["signatures"][ast["name"]]
    args = {**sig["ports"], **sig["parameters"]}
    missing = {name for name, spec in args.items() if spec["required"]} - ast["args"].keys()
    if missing:
        raise ValueError(f"Missing required arguments: {sorted(missing)}")
    return ast


def validate_binding(local, operator, parameters, inputs):
    """Validate the selected structured binding before deterministic DSL compilation."""
    if operator not in local["signatures"]:
        raise ValueError(f"Operator not in Ghat: {operator}")
    if set(parameters) & set(inputs):
        raise ValueError("Parameter and input port names overlap")
    if any(not isinstance(ref, str) or not re.fullmatch(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)?", ref)
           for ref in inputs.values()):
        raise ValueError("Input ports must be data references")
    args = [f"{key}={ref}" for key, ref in inputs.items()]
    args += [f"{key}={_json(value)}" for key, value in parameters.items()]
    return _validate_call(local, f'op {operator}({", ".join(args)})')


def parse_generated_statement(local, statement, step_id, candidate_names, available_refs):
    """Parse a model-written operator statement without rewriting its text."""
    from flowagent.core.execution.ast_builder import ASTBuilder, LiteralString

    ast = Lark(DSL_GRAMMAR, start="op_stmt", parser="lalr",
               transformer=ASTBuilder()).parse(statement)
    if ast["result_var"] != f"step_{step_id}":
        raise ValueError("Unexpected step assignment")
    name, args = ast["name"], ast["args"]
    # Named arguments commute. Validate the joint domain on the *effective*
    # call, without rewriting the statement that is archived and replayed.
    checked_statement = statement
    if name == "sort" and local.get("joint_sort") and set(args) in (
            {"df", "by"}, {"df", "by", "ascending"}):
        ref, keys, flags = args["df"], args["by"], args.get("ascending")
        if (isinstance(ref, str) and not isinstance(ref, LiteralString)
                and isinstance(keys, list) and keys
                and all(isinstance(k, LiteralString) for k in keys)
                and (flags is None or isinstance(flags, list)
                     and all(type(flag) is bool for flag in flags))):
            effective = flags if flags is not None and len(flags) == len(keys) else [True] * len(keys)
            checked_statement = (f"step_{step_id} = op sort(df={ref}, "
                                 f"by={_json(keys)}, ascending={_json(effective)})")
    _parser(local["grammar"]).parse(checked_statement, start="op_stmt")
    if name not in candidate_names:
        raise ValueError(f"Operator outside step candidate pool: {name}")
    signature = local["signatures"][name]
    ports, parameters = signature["ports"], signature["parameters"]
    required = {k for k, spec in {**ports, **parameters}.items() if spec["required"]}
    if required - args.keys():
        raise ValueError(f"Missing required arguments: {sorted(required - args.keys())}")
    inputs = {k: v for k, v in args.items() if k in ports}
    if any(not isinstance(v, str) or isinstance(v, LiteralString) or v not in available_refs
           for v in inputs.values()):
        raise ValueError("Input port must reference an available artifact")
    # Convert only the internal reference namespace for state propagation.
    # The emitted statement is never recompiled or corrected.
    return name, {k: v for k, v in args.items() if k in parameters}, inputs


def generate_dsl_statement(model, local, step, candidate_names, registry, context, binding, output_file, *, aliases=None, parse_with=None):
    """One LLM call: Ghat + current state -> original FlowDSL operator statement."""
    from flowagent.utils.operator_utils import format_operator_signatures

    aliases = {"contract.table": "df"} if aliases is None else aliases
    available = {item["ref"]: aliases.get(item["ref"], item["ref"])
                 for item in binding["available_artifacts"]}
    prompt_binding = {**binding, "available_artifacts": [
        {**item, "ref": available[item["ref"]]} for item in binding["available_artifacts"]]}
    if "sort_options" in binding.get("semantic", {}):
        hint = binding["semantic"]
        prompt_binding["semantic"] = {**hint, "sort_options": [
            {**b, "ref": available[b["ref"]]} for b in hint.get("sort_options", [])]}
    sid = step["step_id"]
    options = format_operator_signatures({name: registry[name] for name in candidate_names})
    prompt = (
        "FlowDSL 直接生成：根据当前步骤、表格摘要、输入工件、算子卡片及 Ghat，"
        "只输出一条合法的 FlowDSL 算子调用语句，不输出 JSON、解释或 Markdown。"
        f"赋值变量必须为 step_{sid}，格式为 step_{sid} = op 算子名(具名参数及输入端口)。"
        "文法中的非终结符是内部规则名，必须展开为终结符；实际调用使用关键字 op、空格和算子名称。"
        "只从当前候选名称选择；输入端口必须引用所列可用工件，不能将引用写成字符串。"
        "使用精确参数名称，保留题目明确要求的方法、分组、阈值和输出。"
        "显式任务约束优先于默认值；枚举只能选择合法值。"
        "按卡片解释区间、比较方向、包含性、缺失值处理与统计口径。"
        "联合确定具有关联约束的参数；仅当默认行为满足任务要求时省略可选参数。"
        "不能实现当前步骤时输出 NO_MATCH，不捏造算子或参数。\n"
        + "步骤意图：" + step["intent"] + "\n能力分类：" + step["category"]
        + "\n表格上下文：" + context
        + "\n输入和任务约束：" + _json(prompt_binding)
        + "\n候选名称：" + ", ".join(candidate_names)
        + "\n算子卡片：" + options
        + "\n局部文法 Ghat：\n" + local["grammar"]
    )
    raw = model.call(prompt)
    Path(output_file).write_text(raw, encoding="utf-8")
    name, params, inputs = parse_generated_statement(parse_with or local, raw, sid, candidate_names,
                                                       set(available.values()))
    reverse = {alias: ref for ref, alias in available.items()}
    return raw, name, params, {key: reverse[value] for key, value in inputs.items()}


def validate_program(local, program):
    """Check a complete FlowDSL against Ghat and required operator parameters."""
    from flowagent.core.execution.ast_builder import ASTBuilder

    _parser(local["grammar"]).parse(program, start="start")
    ast = Lark(DSL_GRAMMAR, start="start", parser="lalr", transformer=ASTBuilder()).parse(program)
    for flow in ast["flows"].values():
        for op in flow["ops"]:
            sig = local["signatures"][op["name"]]
            required = {n for n, s in {**sig["ports"], **sig["parameters"]}.items() if s["required"]}
            if required - op["args"].keys():
                raise ValueError(f'Missing required arguments for {op["name"]}')
    return ast


def specialize_sort(local, bindings, aliases):
    """Constrain the primary key jointly with its port and direction.

    Secondary keys remain free for tie breaking. Recheck the effective direction
    after parsing because PARROT resets mismatched direction lists.
    """
    if not bindings:
        return local
    choices = []
    for b in bindings:
        ref = _terminal(aliases.get(b.ref, b.ref))
        key = _terminal(_json(b.key))
        flag = _terminal(_json(b.ascending))
        choices.append(f'"df" "=" {ref} "," "by" "=" "[" {key} ("," STRING)* "]" '
                       f'"," "ascending" "=" "[" {flag} ("," grammar_bool)* "]"')
    grammar = _materialize(local["signatures"], local["selection"], choices)
    return {**local, "grammar": grammar, "joint_sort": True}
