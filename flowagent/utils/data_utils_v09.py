import os
import pandas as pd
import numpy as np
from collections import Counter
from typing import Dict, Any, Optional
from flowagent.utils.logger import logger

# =========================================================
# 1. 核心修复逻辑：Numpy 类型转换
# =========================================================

def convert_numpy_to_python(obj: Any) -> Any:
    """
    [核心修复] 适配 NumPy 2.0，安全转换 Numpy 数据类型为 Python 原生类型。
    """
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    elif isinstance(obj, (np.floating, float)):
        return float(obj)
    elif isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    elif isinstance(obj, (np.ndarray,)):
        return obj.tolist()
    return obj

# =========================================================
# 2. IO 逻辑：纯净的本地表格加载 (带容错机制)
# =========================================================

def load_local_table(table_path: str, limit: Optional[int] = None) -> pd.DataFrame:
    """
    [纯 IO] 加载本地 CSV/Excel 文件，支持编码自动降级。
    """
    if not isinstance(table_path, str):
        return pd.DataFrame()
        
    # 处理相对路径与绝对路径的兼容性
    if not os.path.exists(table_path):
        potential_path = os.path.join(os.getcwd(), table_path)
        if os.path.exists(potential_path):
            table_path = potential_path
        else:
            logger.error(f"[DataUtils] File not found: {table_path}")
            return pd.DataFrame()

    try:
        # 优先尝试 utf-8，失败则尝试 gbk (适应中文 Windows 环境的数据集)
        try:
            return pd.read_csv(table_path, nrows=limit, encoding='utf-8')
        except UnicodeDecodeError:
            logger.warning(f"[DataUtils] UTF-8 failed, trying GBK for {table_path}")
            return pd.read_csv(table_path, nrows=limit, encoding='gbk')
            
    except Exception as e:
        logger.error(f"[DataUtils] Failed to read CSV '{table_path}': {e}")
        return pd.DataFrame()


# =========================================================
# 3. 核心逻辑：从 DataFrame 提取描述性元数据
# =========================================================

def get_table_preview(df: pd.DataFrame, top_k: int = 3) -> Dict[str, Any]:
    """
    [纯逻辑] 提取 Schema、首尾行数据以及高频值。
    """
    if not isinstance(df, pd.DataFrame) or df.empty:
        return {
            "columns": [],
            "preview_rows": [],
            "frequent_values": {}
        }

    header = df.columns.tolist()
    preview = {
        "columns": header,
        "preview_rows": [],
        "frequent_values": {}
    }

    # 1. 获取样本行 (Head & Tail 增加样本多样性)，并处理 NaN
    # 使用 replace 确保空值在最终 JSON 中是 null 而不是 NaN
    safe_df = df.replace({np.nan: None, pd.NA: None})
    
    try:
        preview["preview_rows"].extend(safe_df.head(1).to_dict("records"))
        if len(df) > 1:
            preview["preview_rows"].extend(safe_df.tail(1).to_dict("records"))
    except Exception as e:
        logger.warning(f"[DataUtils] Error extracting preview rows: {e}")

    # 2. 高频值统计 (保留原始类型)
    for col in header:
        try:
            series = df[col].dropna()
            if series.empty:
                preview["frequent_values"][col] = []
                continue
            
            # 计算高频值 (优化大表速度)
            sample_series = series if len(series) < 5000 else series.sample(5000)
            top_counts = sample_series.value_counts().head(top_k)
            top_vals_numpy = top_counts.index.tolist()
            
            # [关键修复] 逐个应用类型转换
            cleaned_vals = [convert_numpy_to_python(v) for v in top_vals_numpy]
            preview["frequent_values"][col] = cleaned_vals
            
        except Exception as e:
            preview["frequent_values"][col] = [f"Error: {str(e)}"]

    return preview


# =========================================================
# 4. 对外接口：Planner & LLM 的交互封装
# =========================================================

def get_preview_from_source(file_path: str, top_k: int = 3) -> Dict[str, Any]:
    """
    [Wrapper] 提供给外部直接调用的总接口。
    读取文件 -> 提取描述性信息 -> 返回标准字典。
    """
    logger.info(f"[DataUtils] Fetching preview for: {file_path}")

    # 限制读取前 50 行，足以用于 Schema 推断和 few-shot 抽样
    df = load_local_table(file_path, limit=50)

    if df.empty:
        return {
            "error": f"File '{file_path}' is empty or not found.",
            "table_id": file_path,
            "row_count": 0,
            "columns": [],
            "preview_rows": [],
            "frequent_values": {}
        }

    preview_data = get_table_preview(df, top_k)
    
    # 补充基础元数据
    preview_data["table_id"] = file_path
    preview_data["row_count"] = len(df) # 注意：如果是限流读取，此处是局部行数

    return preview_data


def format_table_info_for_llm(table_schemas: Dict[str, Any]) -> str:
    """
    将提取的信息转化为结构化的 Prompt 字符串，显式标记数据为【部分预览】。
    """
    info_parts = []
    
    for table_id, schema in table_schemas.items():
        if "error" in schema:
            info_parts.append(f"Table ID: '{table_id}'\n  Error: {schema['error']}\n")
            continue
            
        header = f"Table ID: '{table_id}'\n"
        header += "⚠️ IMPORTANT: The data below is a PARTIAL PREVIEW. The table contains more rows and values than shown here.\n"
        
        cols = schema.get('columns', [])
        col_str = f"  Columns: {cols}\n"
        
        rows = schema.get('preview_rows', [])
        row_str = ""
        for i, row in enumerate(rows):
            row_str += f"  Row {i+1}: {row}\n"
        if row_str:
            row_str += "  ... (more rows exist) ...\n"
            
        freq_str = ""
        freq_vals = schema.get('frequent_values', {})
        if freq_vals:
            freq_str = "  Frequent Values (Sample):\n"
            for col, vals in freq_vals.items():
                if vals:
                    val_str = str(vals)[:-1] + ", ...]" 
                    freq_str += f"    Column '{col}': {val_str}\n"
        
        info_parts.append(header + col_str + row_str + freq_str)
        
    return "\n\n".join(info_parts)
# =========================================================
# 5. 单元测试：针对 test_ave.csv 的测试逻辑
# =========================================================

if __name__ == "__main__":
    import json

    # 1. 模拟创建一个 test_ave.csv 文件（如果不存在）
    test_file = "data/test_ave.csv"

    # 2. 调用核心接口获取元数据
    print(f"--- Testing get_preview_from_source ---")
    preview_result = get_preview_from_source(test_file, top_k=2)

    # 3. 验证 JSON 兼容性 (检查 convert_numpy_to_python 是否生效)
    try:
        json_str = json.dumps(preview_result, indent=2, ensure_ascii=False)
        print("\n[Output] Preview Dictionary (JSON Compatible):")
        print(json_str)
    except TypeError as e:
        print(f"\n[Error] JSON serialization failed: {e}")

    # 4. 验证 LLM 格式化输出
    print("\n" + "="*50)
    print("--- Testing format_table_info_for_llm ---")
    formatted_prompt = format_table_info_for_llm({test_file: preview_result})
    print(formatted_prompt)