"""DAG 拓扑分层（阶段二 M1 · ⑤ 优化器）。

把 nl2dag 产出的 DAG 按数据依赖做 Kahn 拓扑排序，分成「层」：
同一层的节点互不依赖、可并行执行；跨层串行（保证依赖先于被依赖）。

输入节点结构（见 services/nl2dag_service.convert_ast_to_dag）：
    { "nodeId": str, "inputDataSlots": [{"preNodeId": str|None, ...}], ... }
源节点的 preNodeId 为 None。

零外部依赖（手写 Kahn，便于迁移真实系统）。环 / 悬挂依赖会被检测并报错，
正好服务于 ③ 的 DAG 合法性校验与 ⑪ 的结构纠错。
"""
from typing import Any, Dict, List


class DAGCycleError(ValueError):
    """DAG 存在环或无法完成拓扑排序（残留节点）。"""


def _node_id(node: Dict[str, Any]) -> str:
    return node.get("nodeId") or node.get("node_id")


def build_dependency_edges(nodes: List[Dict[str, Any]]) -> Dict[str, set]:
    """返回节点依赖；拒绝缺失、重复节点和图外依赖，避免错误并行。"""
    names = [_node_id(n) for n in nodes]
    if any(not name or not isinstance(name, str) for name in names):
        raise DAGCycleError("DAG 节点必须有非空字符串 ID")
    if len(set(names)) != len(names):
        raise DAGCycleError("DAG 节点 ID 必须唯一")
    ids = set(names)
    deps: Dict[str, set] = {}
    for n in nodes:
        nid = _node_id(n)
        upstream = set()
        for slot in (n.get("inputDataSlots") or []):
            pre = slot.get("preNodeId")
            if pre:
                if pre not in ids:
                    raise DAGCycleError(f"DAG 节点 {nid} 引用了未知上游 {pre}")
                upstream.add(pre)
        deps[nid] = upstream
    return deps


def topo_layers(nodes: List[Dict[str, Any]]) -> List[List[str]]:
    """Kahn 分层：每轮取入度为 0 的节点为一层，移除后继续。

    返回 [[nodeId,... 第0层], [..第1层], ...]；同层可并行。
    存在环（残留节点入度恒>0）时抛 DAGCycleError。
    """
    deps = build_dependency_edges(nodes)
    remaining = dict(deps)  # nodeId -> 未满足的依赖集合
    layers: List[List[str]] = []

    while remaining:
        # 入度为 0：所有依赖都已在之前的层中被满足
        ready = sorted([nid for nid, ups in remaining.items() if not ups])
        if not ready:
            raise DAGCycleError(f"DAG 存在环或悬挂依赖，残留节点: {sorted(remaining)}")
        layers.append(ready)
        for nid in ready:
            remaining.pop(nid, None)
        ready_set = set(ready)
        for ups in remaining.values():
            ups -= ready_set  # 移除已完成层，释放下游
    return layers


def annotate_layers(flow_dag: Dict[str, Any]) -> Dict[str, Any]:
    """在 flow_dag 上附加 layers 字段（原地返回）。执行器据此并行调度。

    非法 DAG 不抛断主链：记录 layers=None 与 layer_error，调用方回退串行。
    """
    nodes = (flow_dag or {}).get("nodes") or []
    try:
        flow_dag["layers"] = topo_layers(nodes)
        flow_dag["layer_error"] = None
    except DAGCycleError as exc:
        flow_dag["layers"] = None
        flow_dag["layer_error"] = str(exc)
    return flow_dag
