import yaml
import os

# =======================================================
# 1. 定义自定义类，用于标记需要“紧凑格式”的数据
# =======================================================
class CompactList(list):
    """用于强制生成 [item1, item2] 格式的列表"""
    pass

class CompactDict(dict):
    """用于强制生成 {key: val} 格式的字典"""
    pass

class BlockString(str):
    """用于强制生成 | 格式的多行字符串"""
    pass

# =======================================================
# 2. 配置 PyYAML 的 Representer
# =======================================================
def _repr_compact_list(dumper, data):
    return dumper.represent_sequence('tag:yaml.org,2002:seq', data, flow_style=True)

def _repr_compact_dict(dumper, data):
    return dumper.represent_mapping('tag:yaml.org,2002:map', data, flow_style=True)

def _repr_block_string(dumper, data):
    if '\n' in data:
        return dumper.represent_scalar('tag:yaml.org,2002:str', data, style='|')
    return dumper.represent_scalar('tag:yaml.org,2002:str', data)

# 注册到 safe_dump 或 dump 使用的默认 Dumper
yaml.add_representer(CompactList, _repr_compact_list)
yaml.add_representer(CompactDict, _repr_compact_dict)
yaml.add_representer(BlockString, _repr_block_string)
# 同时也注册到 SafeDumper 以防万一
yaml.add_representer(CompactList, _repr_compact_list, Dumper=yaml.SafeDumper)
yaml.add_representer(CompactDict, _repr_compact_dict, Dumper=yaml.SafeDumper)
yaml.add_representer(BlockString, _repr_block_string, Dumper=yaml.SafeDumper)

# =======================================================
# 3. 核心转换函数
# =======================================================
def convert_to_compact_structure(data: dict) -> dict:
    """
    将普通的 dict 数据转换为带有 Compact 标记的数据结构，
    以便 yaml.dump 时能生成混合风格。
    """
    new_data = data.copy()

    # 1. 处理 Parameters (列表中的每个字典都变成 CompactDict)
    # 目标效果: - {name: x, type: y...}
    if 'parameters' in new_data and isinstance(new_data['parameters'], list):
        new_params = []
        for p in new_data['parameters']:
            if isinstance(p, dict):
                new_params.append(CompactDict(p))
            else:
                new_params.append(p)
        new_data['parameters'] = new_params # 注意：列表本身不需要 Compact，是里面的元素需要

    # 2. 处理简单的 String List (requirements, tags, statistical_assumptions)
    # 目标效果: ["a", "b"]
    compact_keys = ['requirements', 'statistical_assumptions', 'tags']
    for key in compact_keys:
        if key in new_data and isinstance(new_data[key], list):
            new_data[key] = CompactList(new_data[key])

    # 3. 处理 Example Code (确保使用 | 块格式)
    if 'example' in new_data and isinstance(new_data['example'], dict):
        if 'code' in new_data['example']:
            code_str = new_data['example']['code']
            if isinstance(code_str, str) and '\n' in code_str:
                new_data['example']['code'] = BlockString(code_str)

    return new_data

def save_card_to_yaml(data: dict, file_path: str):
    """
    将数据转换为紧凑格式并保存为 YAML
    """
    # 1. 转换数据结构
    compact_data = convert_to_compact_structure(data)
    
    # 2. 确保目录存在
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    
    # 3. 保存
    with open(file_path, 'w', encoding='utf-8') as f:
        # allow_unicode=True: 显示中文
        # sort_keys=False: 保持字段顺序
        # default_flow_style=None: 让自定义类的 representer 决定风格
        yaml.dump(compact_data, f, allow_unicode=True, sort_keys=False, width=1000)