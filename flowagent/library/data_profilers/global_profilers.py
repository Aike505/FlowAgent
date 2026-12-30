import pandas as pd
from typing import Dict

def get_table_dimensions(df: pd.DataFrame) -> Dict:
    """获取表格的行数和列数。"""
    rows, cols = df.shape
    return {'row_count': rows, 'column_count': cols}

def get_memory_usage(df: pd.DataFrame) -> Dict:
    """获取DataFrame的内存占用，单位为MB。"""
    mem_usage_bytes = df.memory_usage(deep=True).sum()
    mem_usage_mb = round(mem_usage_bytes / 1024**2, 2)
    return {'memory_usage_mb': mem_usage_mb}

def get_duplicate_rows_info(df: pd.DataFrame) -> Dict:
    """获取重复行的数量。"""
    return {'duplicate_row_count': int(df.duplicated().sum())}