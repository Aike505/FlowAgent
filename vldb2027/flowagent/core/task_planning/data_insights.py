"""将表格摘要中的质量证据转成可追溯、有限范围的建模假设。"""
from __future__ import annotations

import re
from dataclasses import replace


def derive_modeling_insights(instruction, table_schema):
    """输入公开需求和汇总结构；输出不含原始行、不使用 Gold 的洞察列表。"""
    if len(table_schema) != 1 or not re.search(r"\b(?:regression|train.*model)\b|回归|训练.*模型", instruction, re.I | re.S):
        return []
    if re.search(r"\b(?:do not|don't|never|without|no)\s+(?:perform\s+|apply\s+|any\s+|further\s+|data\s+)*(?:clean\w*|preprocess\w*|imput\w*)\b|(?:不要|不得|禁止|无需).{0,12}(?:清洗|预处理|填补|插补)", instruction, re.I):
        return []
    # 用户已指定缺失值策略或禁止处理时，保留其原始约束。
    if (re.search(r"\b(?:missing|null|nan)\b|缺失|空值", instruction, re.I)
            and re.search(r"\b(?:drop|remove|delete|impute|fill|replace|without|do not|don't)\b|删除|剔除|填补|填充|插补|禁止|不得", instruction, re.I)):
        return []
    schema = next(iter(table_schema.values()))
    findings = []
    summary = schema.get("table_summary", {})
    rows = (summary.get("shape") or [None])[0]
    if not rows:
        return []
    for stat in summary.get("columns", []):
        column = stat["name"]
        missing = stat.get("missing", 0)
        if not missing or missing / rows > 0.5:
            continue
        if not re.search(rf"(?<![A-Za-z0-9_]){re.escape(column)}(?![A-Za-z0-9_])", instruction, re.I):
            continue
        findings.append({"column": column, "missing_count": missing,
                         "missing_fraction": missing / rows, "scope": "complete_table"})
    if not findings:
        return []
    return [{"kind": "model_feature_missingness", "table": schema.get("logical_name") or schema.get("table_name"),
             "columns": findings, "decision": "impute", "decision_source": "data_profile_and_default_modeling_policy",
             "method": "fit numeric median and categorical most-frequent imputation on training rows only; never impute target",
             "status": "assumption_not_user_instruction"}]


def attach_modeling_insights(plan, insights):
    """把明确标记的模型特征填补决策附加到对应建模 Flow。"""
    if not insights:
        return plan
    updated = []
    for task in plan.subtasks:
        relevant = [item for item in insights if f"contract.{item['table']}" in task.inputs.values()]
        if relevant and re.search(r"\b(?:train|fit|predict|regression|model)\b|训练|预测|回归|模型", task.goal, re.I):
            detail = ", ".join(f"{x['column']}={x['missing_count']}" for x in relevant[0]["columns"])
            goal = (task.goal + "\n[DATA_POLICY:missing_policy=impute] Data-profile insight: missing values in "
                    + detail + "; impute missing model features using training-only median for numeric and "
                    "most-frequent for categorical columns. Never impute missing target values. "
                    "This is a system modeling assumption, not an instruction from the user.")
            task = replace(task, goal=goal)
        updated.append(task)
    return replace(plan, subtasks=tuple(updated))


def fold_training_imputation(steps, goal):
    """只收缩直接依赖的训练内填补步骤，防止在切分前全量拟合填补器。"""
    if "[DATA_POLICY:missing_policy=impute]" not in goal:
        return steps, False
    result = [dict(step) for step in steps]
    for step in result:
        text = str(step.get("intent", ""))
        if not re.search(r"\b(?:impute|imputation|fill)\b|填补|填充|插补", text, re.I):
            continue
        children = [x for x in result if step.get("step_id") in x.get("dependencies", [])]
        if len(children) != 1 or children[0].get("dependencies") != [step.get("step_id")]:
            continue
        child = children[0]
        current = child
        seen = set()
        encoded_steps = []
        # 编码节点可能位于填补与建模之间；只允许单链，并最终必须到达训练步骤。
        terminal_encoding = False
        while not re.search(r"\b(?:train|fit)\b.*\b(?:model|regression)\b|训练.*(?:模型|回归)", str(current.get("intent", "")), re.I):
            if current.get("step_id") in seen or not re.search(r"encod|编码", str(current.get("intent", "")), re.I):
                break
            seen.add(current.get("step_id"))
            encoded_steps.append(current)
            following = [x for x in result if current.get("step_id") in x.get("dependencies", [])]
            if not following and re.search(r"\b(?:train|fit)\b.*\b(?:model|regression)\b|训练.*(?:模型|回归)", goal, re.I):
                terminal_encoding = True
                break
            if len(following) != 1 or following[0].get("dependencies") != [current.get("step_id")]:
                break
            current = following[0]
        if not terminal_encoding and not re.search(r"\b(?:train|fit)\b.*\b(?:model|regression)\b|训练.*(?:模型|回归)", str(current.get("intent", "")), re.I):
            continue
        target = current
        target["dependencies"] = list(step.get("dependencies", []))
        target["intent"] += "; use one-hot encoding and impute missing features inside the model pipeline using training data only"
        if terminal_encoding:
            target["intent"] = "Train the regression model and evaluate the requested metric; use one-hot encoding and impute missing features inside the model pipeline using training data only"
            if re.search(r"\baccuracy\b|准确率", goal, re.I):
                target["produced_fields"] = ["prediction_accuracy"]
        return [x for x in result if x is not step and (x not in encoded_steps or x is target)], True
    return steps, False


def repair_training_pipeline(ast, available_fields, goal):
    """仅折叠由单个建模节点直接消费的整表填补，不能安全改写时拒绝。"""
    from copy import deepcopy
    if "[DATA_POLICY:missing_policy=impute]" not in goal:
        return ast, False
    ast = deepcopy(ast)
    changed = False
    for body in ast.values():
        ops = body.get("ops", [])
        for model in [x for x in ops if x.get("name") == "simple_regression"]:
            args = model.get("args", {})
            if args.get("missing_policy") != "impute":
                args["missing_policy"] = "impute"
                changed = True
            ref = args.get("df", "")
            by_id = {x.get("result_var"): x for x in ops}
            parent = by_id.get(str(ref).split(".")[0])
            while parent and parent.get("name") in {"fill_missing_values", "drop_missing_rows"}:
                old = parent.get("result_var")
                users = [op for op in ops if any(str(value).split(".")[0] == old
                         for value in op.get("args", {}).values())]
                if users != [model] or not parent.get("args", {}).get("df"):
                    raise ValueError("Training-only imputation cannot safely remove a shared preprocessing step")
                args["df"] = parent["args"]["df"]
                ops.remove(parent)
                changed = True
                parent = by_id.get(str(args["df"]).split(".")[0])
            if parent and parent.get("name") == "select_columns":
                fields = parent.get("args", {}).get("fields")
                target = args.get("target")
                if isinstance(fields, list) and target in available_fields and target not in fields:
                    fields.append(target)
                    changed = True
                features = args.get("features")
                if args.get("encoding") == "onehot" and isinstance(features, list) and isinstance(fields, list):
                    grounded = []
                    for feature in features:
                        if feature in fields:
                            grounded.append(feature)
                            continue
                        sources = [f for f in fields if str(feature).startswith(str(f) + "_")
                                   and re.search(rf"(?<![A-Za-z0-9_]){re.escape(str(f))}(?![A-Za-z0-9_])", goal, re.I)]
                        if len(sources) != 1:
                            raise ValueError(f"Cannot ground encoded feature: {feature}")
                        grounded.append(sources[0])
                    grounded = list(dict.fromkeys(grounded))
                    if grounded != features:
                        args["features"] = grounded
                        changed = True
        if any(x.get("name") in {"fill_missing_values", "drop_missing_rows"} for x in ops):
            raise ValueError("Separate missing-value preprocessing would modify the full table before model splitting")
    return ast, changed
