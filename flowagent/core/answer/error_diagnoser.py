"""执行错误分诊（阶段三 ⑪ 自纠错）。

输入：执行器(run_dag)返回的 results（含失败节点的 error_trace / error）。
输出：分诊结论 + 给规划层的修复反馈文本（注入 planner feedback 重生成）。

参考 Reflexion(语言反馈自省)/Self-Debug(按错误定位修复)：把运行时错误转成
结构化的"语言反馈"，驱动重新规划/调参/改 DAG。
"""
import re
from typing import Any, Dict, List


def _failed(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [r for r in (results or []) if r.get("jobStatus") == "JOB_FAILED"]


def diagnose(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """对执行结果分诊。返回 {has_error, items:[{node, op, kind, action, hint}], feedback}。"""
    items: List[Dict[str, Any]] = []
    for r in _failed(results):
        op = r.get("operatorName") or "?"
        node = r.get("nodeId")
        trace = r.get("error_trace") or {}
        msg = str(trace.get("message") or r.get("error") or "")
        etype = trace.get("errorType") or ""
        kind, action, hint = _classify(op, etype, msg)
        items.append({"node": node, "op": op, "kind": kind, "action": action, "hint": hint, "message": msg[:200]})
    return {
        "has_error": bool(items),
        "items": items,
        "feedback": _format_feedback(items),
    }


def _classify(op: str, etype: str, msg: str):
    """按错误类型/信息分诊出修复动作。"""
    m = msg.lower()
    # 列不存在 / 列坍缩
    if etype in ("KeyError",) or "找不到以下列" in msg or "找不到列" in msg or "not in" in m and "column" in m:
        cols = re.findall(r"找不到以下列[:：]?\s*\[([^\]]*)\]", msg)
        return ("列引用错误", "replan",
                f"算子 {op} 引用了输入数据中不存在或已被上游聚合坍缩的列{('：'+cols[0]) if cols else ''}。"
                f"请改用真实存在的列名；若需多个聚合指标，prep_group_agg 用 metrics 参数一次聚合，"
                f"不要在下游引用已坍缩的原始列。")
    # 参数取值非法
    if "参数取值非法" in msg or "不在枚举" in msg or "超过" in msg or "范围" in msg:
        return ("参数取值非法", "fix_param",
                f"算子 {op} 的参数取值不合法：{msg[:120]}。请改用算子卡片允许的枚举值/取值范围。")
    # 目标列无效（占位符）
    if "target_col" in m and ("无效值" in msg or "null" in m or "none" in m):
        return ("参数缺失", "fix_param",
                f"算子 {op} 的 target_col 收到无效/占位值，请指定一个真实存在的数值列。")
    # 算子缺失 / 端口
    if etype == "OperatorNotFound" or "找不到 on_run" in msg:
        return ("算子缺失", "fix_dag",
                f"算子 {op} 在算子库中不存在或未同步，请改用库内已有算子完成该步骤。")
    # 兜底：运行时错误 → 重规划并附摘要
    return ("运行时错误", "replan",
            f"算子 {op} 执行失败：{msg[:150]}。请检查该步骤的算子选择与参数是否合理，必要时调整流程。")


def _format_feedback(items: List[Dict[str, Any]]) -> str:
    """汇总成给 DSL 重生成的反馈文本。"""
    if not items:
        return ""
    lines = ["[执行失败反馈] 上一版流程在真实执行时报错，请针对性修正后重新生成 DSL："]
    for it in items:
        lines.append(f"  - 步骤算子 {it['op']}（{it['kind']}）：{it['hint']}")
    return "\n".join(lines)
