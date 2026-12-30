import os
import pandas as pd
import numpy as np
from typing import Dict, Any, Optional
from flowagent.utils.logger import logger


def numeric_with_verified_intervals(df: pd.DataFrame, column: str, *, errors: str = "raise") -> pd.Series:
    """仅当同名中位数列逐行验证成功时，保留“点估计[下限-上限]”的点估计。"""
    raw = df[column]
    companion = f"{column}_median"
    if companion not in df.columns:
        return pd.to_numeric(raw, errors=errors)
    text = raw.astype("string").str.strip()
    parts = text.str.extract(r"^([+-]?\d+(?:\.\d+)?)\s*\[([+-]?\d+(?:\.\d+)?)-([+-]?\d+(?:\.\d+)?)\]$")
    marked = parts[0].notna()
    if not marked.any():
        return pd.to_numeric(raw, errors=errors)
    point = pd.to_numeric(parts[0], errors="coerce")
    lower = pd.to_numeric(parts[1], errors="coerce")
    upper = pd.to_numeric(parts[2], errors="coerce")
    reference = pd.to_numeric(df[companion], errors="coerce")
    valid = point.eq(reference) & lower.le(point) & point.le(upper)
    if not bool(valid.loc[marked].fillna(False).all()):
        # 附加列不能证明该表示的含义，保持原算子的严格/强制转换语义。
        return pd.to_numeric(raw, errors=errors)
    values = raw.astype("object").copy()
    values.loc[marked] = point.loc[marked]
    from flowagent.utils.audit import audit
    audit("verified_interval_numeric_parse", column=column, evidence_column=companion,
          validated_rows=int(marked.sum()), method="point_in_interval_and_matching_median_column")
    return pd.to_numeric(values, errors=errors)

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
        if pd.isna(obj) or np.isinf(obj):
            return None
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
        
    if not os.path.exists(table_path):
        potential_path = os.path.join(os.getcwd(), table_path)
        if os.path.exists(potential_path):
            table_path = potential_path
        else:
            logger.error(f"[DataUtils] File not found: {table_path}")
            return pd.DataFrame()

    try:
        ext = os.path.splitext(table_path)[-1].lower()
        if ext == ".csv":
            try:
                return pd.read_csv(table_path, nrows=limit, encoding='utf-8')
            except UnicodeDecodeError:
                logger.warning(f"[DataUtils] UTF-8 failed, trying GBK for {table_path}")
                return pd.read_csv(table_path, nrows=limit, encoding='gbk')
        elif ext in [".xls", ".xlsx"]:
            df = pd.read_excel(table_path)
            return df.head(limit) if limit else df
        else:
            logger.error(f"[DataUtils] Unsupported file format: {ext}")
            return pd.DataFrame()
            
    except Exception as e:
        logger.error(f"[DataUtils] Failed to read '{table_path}': {e}")
        return pd.DataFrame()

