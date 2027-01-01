from typing import Dict, List, Any


def format_retrieval_text(card: Dict) -> str:
    """Extract semantic retrieval text without serializing interface metadata."""
    lines = [f"Operator: {card.get('name', '')}",
             f"Description: {card.get('description', '')}",
             "Parameters:"]
    params = list(card.get("input_ports", [])) + list(
        card.get("parameter_schema", card.get("parameters", card.get("args", [])))
    )
    for param in params:
        if isinstance(param, str):
            lines.append(param.split(":", 1)[0].strip())
        else:
            lines.append(f"{param['name']}: {param.get('description') or ''}")
    return "\n".join(lines)

def format_operator_signatures(operators_dict: Dict, execution_plan: List[Dict] = None) -> str:
    """
    生成增强型算子 API 签名文档 (Enhanced Operator Signatures)。
    提取算子名称、一句话描述，以及各个参数的详细说明（包含类型），供大模型精准填参和语义校验。
    兼容 'parameters' 和 'args' 两种字段命名。
    """
    signatures = []
    seen_ops = set()
    
    # ==========================================
    # 1. 确定要展示哪些算子 (保持原有的精确过滤逻辑)
    # ==========================================
    target_ops = []
    
    # 总是包含基础加载算子
    if 'load_table' in operators_dict:
        target_ops.append(operators_dict['load_table'])
        seen_ops.add('load_table')
    
    if execution_plan:
        # 只提取 Plan 中用到的
        for step in execution_plan:
            op_name = step.get('operator_name')
            if op_name and op_name in operators_dict and op_name not in seen_ops:
                target_ops.append(operators_dict[op_name])
                seen_ops.add(op_name)
    else:
        # 提取全部
        target_ops = list(operators_dict.values())

    # ==========================================
    # 2. 格式化增强型签名
    # ==========================================
    for op_data in target_ops:
        card = op_data.get('card', {})
        op_name = card.get('name', 'unknown_op')
        desc = card.get('description', '无描述')
        
        raw_args = list(card.get('input_ports', [])) + list(
            card.get('parameter_schema', card.get('parameters', card.get('args', [])))
        )
        
        params_sig_list = []      # 用于存放单行签名括号里的内容
        param_details_list = []   # 用于存放下方展开的详细参数说明
        
        # 情况 A: 参数列表 [{"name": "col", "type": "str", "description": "..."}, ...]
        if isinstance(raw_args, list):
            for p in raw_args:
                # 兼容字符串形式的参数定义
                if isinstance(p, str):
                    params_sig_list.append(p)
                    continue
                    
                p_name = p.get('name')
                
                # Input ports are real arguments; omitting df made reviewers
                # invent signature errors for valid operator calls.
                if not p_name:
                    continue
                
                p_type = p.get('data_type', p.get('dataType', p.get('type', 'Any')))
                allowed_values = p.get('allowed_values') or []
                p_str = f"{p_name}: {p_type}" + (" (enum)" if allowed_values else "")
                params_sig_list.append(p_str)

                p_desc = (p.get('description') or '').strip()
                is_required = p.get('required') is True or p.get('optional') is False
                req_str = "必填" if is_required else "可选"
                metadata = [req_str]
                if "default" in p:
                    default = p["default"]
                    default_text = default if isinstance(default, str) else str(default).lower() if isinstance(default, bool) else str(default)
                    metadata.append(f"default={default_text}")
                if allowed_values:
                    values_text = ", ".join(str(value) for value in allowed_values)
                    metadata.append(f"allowed_values=[{values_text}]")

                desc_suffix = f": {p_desc}" if p_desc else ""
                argument_kind = "输入端口" if p in card.get('input_ports', []) else "参数"
                param_details_list.append(
                    f"  * {argument_kind} `{p_name}` (`{p_type}`) "
                    f"[{'; '.join(metadata)}]{desc_suffix}"
                )
                    
        # 情况 B: 字典定义 {"col": "str", ...} (简单定义，通常没有 description)
        elif isinstance(raw_args, dict):
             for k, v in raw_args.items():
                if k in ['df', 'input', 'dfs']: continue
                params_sig_list.append(f"{k}: {v}")
                # 简单字典定义也补全到详细列表里，助力 Semantic Validator
                param_details_list.append(f"  * 参数 `{k}` (`{v}`) [必填]")
        
        # 情况 C: 字符串 (很少见，兜底)
        elif isinstance(raw_args, str):
            params_sig_list.append(raw_args)
        
        # 3. 拼装主签名行
        logical_category = card.get('category', 'unknown')
        input_type = card.get('input_type', 'unknown')
        output_type = card.get('output_type', 'unknown')
        stage_role = card.get('stage_role', 'unknown')

        sig_header = (
            f"- {op_name}({', '.join(params_sig_list)}): {desc} "
            f"[category={logical_category}, input={input_type}, output={output_type}, stage_role={stage_role}]"
        )
        signatures.append(sig_header)
        if card.get('plan_rewrite_capabilities'):
            signatures.append('  * 可覆盖的流程能力: ' + str(card['plan_rewrite_capabilities']))

        # 4. 追加详细参数说明行
        if param_details_list:
            signatures.extend(param_details_list)

        returns = card.get('returns', {})
        output_ports = returns.get('output_ports', []) if isinstance(returns, dict) else []
        for port in output_ports:
            port_id = port.get('portId', 'out_1')
            data_type = port.get('dataType', 'Any')
            port_desc = port.get('description', '').strip()
            desc_suffix = f": {port_desc}" if port_desc else ""
            signatures.append(f"  * returns `{port_id}` (`{data_type}`){desc_suffix}")
            
    return "\n".join(signatures)
