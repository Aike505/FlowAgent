"""列引用 schema 校验（规划阶段·确定性）。

数据分析 DSL 的高频错误：规划在下游引用了**不存在的列**或**已被上游算子坍缩掉的列**
（如 prep_group_agg 后只剩 group_by 列 + 新列，原 amount 列消失，下游再引用 amount 必失败）。

本模块在【规划阶段】对 execution_plan 做静态推演：逐算子计算"可用列集"，校验每步参数里
的列引用是否在其输入列集中。返回结构化错误，供 planner 反馈重生成（非执行后纠错）。

设计原则：宁可放过不可误杀——未知算子/未知变换一律按"透传输入列"处理，只对高置信
的列坍缩/裁剪算子严格校验。
"""
from typing import Any, Dict, List, Optional

# 引用"已有列"的参数（需校验存在性）。new_col_name 等输出列不校验。
COLUMN_REF_KEYS = ["target_col", "group_by", "feature_cols", "columns",
                   "x_axis", "y_axis", "color", "value_col", "group_col", "target"]


def _norm(c: Any) -> str:
    return str(c).strip().lower()


def _as_list(v: Any) -> List[str]:
    if v is None:
        return []
    if isinstance(v, list):
        return [str(x) for x in v]
    return [str(v)]


def _table_cols(table_schema: Dict[str, Any], tid: str) -> Optional[set]:
    """从 table_schema 取某表真实列集（小写）。取不到返回 None=未知。"""
    if not tid or not isinstance(table_schema, dict):
        return None
    info = table_schema.get(tid)
    if not isinstance(info, dict):
        return None
    cd = info.get("columnDetails")
    if isinstance(cd, dict) and cd:
        return {_norm(c) for c in cd.keys()}
    cols = info.get("columns") or info.get("fields")
    if isinstance(cols, list) and cols:
        return {_norm(c) for c in cols}
    return None


def _output_cols(op: str, params: Dict[str, Any], in_cols: Optional[set],
                 table_schema: Dict[str, Any]) -> Optional[set]:
    """推演算子输出列集。None 表示未知（下游对该分支不做严格校验）。"""
    if op in ("io_table", "io_database"):
        return _table_cols(table_schema, params.get("table_id") or params.get("name") or "")
    if in_cols is None:
        return None
    if op == "prep_select_columns":
        cols = {_norm(c) for c in _as_list(params.get("columns"))}
        return cols or in_cols
    if op == "prep_group_agg":
        # 坍缩：只剩 group_by 列 + 新指标列（单指标 new_col_name 或多指标 metrics[].name）
        out = {_norm(c) for c in _as_list(params.get("group_by"))}
        metrics = params.get("metrics")
        if isinstance(metrics, str):
            import json as _json
            try:
                metrics = _json.loads(metrics)
            except Exception:
                metrics = None
        if isinstance(metrics, list) and metrics:
            for m in metrics:
                if isinstance(m, dict):
                    out.add(_norm(m.get("name") or f"{m.get('col')}_{m.get('agg','sum')}"))
        else:
            new = params.get("new_col_name") or (
                f"{params.get('target_col')}_{params.get('aggregate','count')}" if params.get("target_col") else None)
            if new:
                out.add(_norm(new))
        return out or in_cols
    if op == "prep_transform":
        out = set(in_cols)
        if params.get("name"):
            out.add(_norm(params.get("name")))
        return out
    if op in ("prep_encode", "pred_train_test_split", "prep_scale", "prep_impute",
              "prep_clean", "prep_filter", "prep_sort", "prep_anomaly"):
        return in_cols  # 行级/不改变列名（encode 独热会加列，放宽为透传）
    if op in ("prep_join",):
        return None  # join 列并集难精确推演，放宽
    return None  # 未知算子：透传未知，不误杀


def check_plan_columns(execution_plan: List[Dict[str, Any]],
                       table_schema: Dict[str, Any]) -> List[Dict[str, Any]]:
    """校验执行计划的列引用。返回错误列表（空=通过）。

    每项错误：{step_id, operator, param, missing:[...], available:[...]}
    """
    errors: List[Dict[str, Any]] = []
    out_by_step: Dict[Any, Optional[set]] = {}

    for node in execution_plan:
        sid = node.get("step_id")
        op = node.get("operator_name")
        params = node.get("suggested_params") or {}
        deps = node.get("dependencies") or []

        # 输入列集 = 各依赖输出列并集；无依赖则未知（源算子自行解析）
        in_cols: Optional[set] = None
        dep_known = [out_by_step.get(d) for d in deps if d in out_by_step]
        if dep_known and all(c is not None for c in dep_known):
            in_cols = set()
            for c in dep_known:
                in_cols |= c
        elif dep_known:
            in_cols = None  # 有依赖但某上游未知 → 整体未知，放宽

        # 校验列引用（仅当输入列集已知）
        if in_cols is not None and op not in ("io_table", "io_database"):
            for key in COLUMN_REF_KEYS:
                if key not in params:
                    continue
                refs = [_norm(c) for c in _as_list(params.get(key)) if str(c).strip()]
                missing = [c for c in refs if c and c not in in_cols]
                if missing:
                    errors.append({
                        "step_id": sid, "operator": op, "param": key,
                        "missing": missing, "available": sorted(in_cols),
                    })
            # prep_filter 的 conditions.items[].column 是嵌套列引用，单独提取校验
            conds = params.get("conditions")
            cond_items = conds.get("items") if isinstance(conds, dict) else conds
            if isinstance(cond_items, list):
                cmiss = [_norm(it.get("column")) for it in cond_items
                         if isinstance(it, dict) and it.get("column")
                         and _norm(it.get("column")) not in in_cols]
                if cmiss:
                    errors.append({
                        "step_id": sid, "operator": op, "param": "conditions.column",
                        "missing": cmiss, "available": sorted(in_cols),
                    })

        out_by_step[sid] = _output_cols(op, params, in_cols, table_schema)

    return errors


def check_dsl_columns(dsl_ast: Dict[str, Any], table_schema: Dict[str, Any]) -> List[Dict[str, Any]]:
    """对【生成的 DSL 的 AST】做列引用校验（比 plan 级更彻底：能看到 dsl_generator
    自由发挥新增的步骤、conditions、串联 group_agg 等）。

    dsl_ast 结构（validation.parser 产出）：{"main": {"ops": [{"name","args","result_var"}]}}
    依赖通过 args 里的 "tN.out_x" 引用体现。
    """
    flow = dsl_ast.get("main") if isinstance(dsl_ast, dict) else None
    if not isinstance(flow, dict):
        # 兼容 {flow_name: {ops:[...]}} 顶层
        for v in (dsl_ast or {}).values():
            if isinstance(v, dict) and "ops" in v:
                flow = v
                break
    ops = (flow or {}).get("ops") or []
    errors: List[Dict[str, Any]] = []
    out_by_var: Dict[str, Optional[set]] = {}

    for idx, op in enumerate(ops):
        if not isinstance(op, dict):
            continue
        name = op.get("name") or op.get("operator")
        args = op.get("args") or op.get("arguments") or {}
        var = op.get("result_var") or op.get("assign") or f"t{idx+1}"

        # 输入列集：从 args 里形如 "tN.out_x" 的引用找上游 var
        upstream_vars = []
        for v in args.values():
            if isinstance(v, str) and "." in v:
                ref = v.split(".", 1)[0]
                if ref in out_by_var:
                    upstream_vars.append(ref)
        in_cols: Optional[set] = None
        known = [out_by_var.get(u) for u in upstream_vars]
        if known and all(c is not None for c in known):
            in_cols = set()
            for c in known:
                in_cols |= c

        # 校验列引用
        if in_cols is not None and name not in ("io_table", "io_database"):
            for key in COLUMN_REF_KEYS:
                if key in args:
                    miss = [_norm(c) for c in _as_list(args.get(key)) if str(c).strip()
                            and _norm(c) not in in_cols]
                    if miss:
                        errors.append({"step_id": var, "operator": name, "param": key,
                                       "missing": miss, "available": sorted(in_cols)})
            conds = args.get("conditions")
            items = conds.get("items") if isinstance(conds, dict) else conds
            if isinstance(items, list):
                cmiss = [_norm(it.get("column")) for it in items
                         if isinstance(it, dict) and it.get("column")
                         and _norm(it.get("column")) not in in_cols]
                if cmiss:
                    errors.append({"step_id": var, "operator": name, "param": "conditions.column",
                                   "missing": cmiss, "available": sorted(in_cols)})

        # 推演输出列（io_table 用 table_schema）
        out_by_var[var] = _output_cols(name, args, in_cols, table_schema)
    return errors


def format_errors(errors: List[Dict[str, Any]]) -> str:
    """把列错误格式化成给 DSL 生成器的反馈文本。"""
    if not errors:
        return ""
    lines = ["[列引用错误] 以下步骤引用了输入数据中不存在或已被上游算子坍缩的列，请修正列名或删除多余步骤："]
    for e in errors:
        lines.append(
            f"  - 步骤 {e['step_id']} 算子 {e['operator']} 的参数 {e['param']} 引用了不存在的列 {e['missing']}；"
            f"该步骤可用列仅为 {e['available']}。"
        )
    lines.append("注意：prep_group_agg 执行后只保留 group_by 列与 new_col_name 新列，原始明细列会丢失，下游不可再引用。")
    return "\n".join(lines)
