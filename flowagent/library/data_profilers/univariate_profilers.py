"""
单变量分析算子: 负责深入分析每一个数据列的内在特性。
"""
import pandas as pd
from scipy import stats
from typing import Dict

def infer_semantic_type(series: pd.Series) -> Dict:
    """根据启发式规则推断列的语义类型。"""
    num_unique = series.nunique()
    total_count = len(series)
    
    if pd.api.types.is_bool_dtype(series):
        return {'semantic_type': 'boolean'}
    if pd.api.types.is_datetime64_any_dtype(series):
        return {'semantic_type': 'datetime'}
    if num_unique == 1:
        return {'semantic_type': 'constant'}
    if num_unique == total_count and pd.api.types.is_numeric_dtype(series):
        return {'semantic_type': 'unique_id'}
    if pd.api.types.is_numeric_dtype(series):
        # 如果唯一值比例较低，也可能被视为分类
        if num_unique / total_count < 0.05 and num_unique < 50:
            return {'semantic_type': 'categorical'}
        return {'semantic_type': 'continuous'}
    return {'semantic_type': 'categorical'}

def calculate_missing_info(series: pd.Series) -> Dict:
    """计算缺失值百分比。"""
    missing_percentage = round(series.isnull().sum() / len(series) * 100, 2)
    return {'missing_percentage': missing_percentage}

def detect_outliers(series: pd.Series) -> Dict:
    """使用IQR方法探测异常值百分比。"""
    if not pd.api.types.is_numeric_dtype(series):
        return {'outlier_percentage': 0.0}
    
    Q1 = series.quantile(0.25)
    Q3 = series.quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    outliers = series[(series < lower_bound) | (series > upper_bound)]
    outlier_percentage = round(len(outliers) / len(series) * 100, 2)
    return {'outlier_percentage': outlier_percentage}

def test_normality(series: pd.Series, alpha: float = 0.05) -> Dict:
    """执行Shapiro-Wilk正态性检验。"""
    if not pd.api.types.is_numeric_dtype(series) or series.nunique() < 3 or len(series.dropna()) < 3:
        return {'is_normal': None, 'normality_p_value': None}
    
    try:
        _, p_value = stats.shapiro(series.dropna())
        is_normal = p_value > alpha
        return {'is_normal': is_normal, 'normality_p_value': round(p_value, 4)}
    except Exception:
        return {'is_normal': None, 'normality_p_value': None}
        
def calculate_distribution_shape(series: pd.Series) -> Dict:
    """计算偏度和峰度。"""
    if not pd.api.types.is_numeric_dtype(series):
        return {'skewness': None, 'kurtosis': None}
    return {'skewness': round(series.skew(), 2), 'kurtosis': round(series.kurt(), 2)}

def generate_distribution_summary(series: pd.Series, bins: int = 10) -> Dict:
    """
    为连续变量生成一个紧凑的可视化摘要（直方图数据）。
    """
    if not pd.api.types.is_numeric_dtype(series) or series.nunique() < 3:
        return {'visualization_summary': None}
    
    # 使用numpy的histogram函数计算分箱的频数和边界
    try:
        counts, bin_edges = np.histogram(series.dropna(), bins=bins)
        return {
            'visualization_summary': {
                'histogram': {
                    'bin_counts': counts.tolist(), # 转换为纯列表以便YAML序列化
                    'bin_edges': [round(e, 4) for e in bin_edges.tolist()]
                }
            }
        }
    except Exception:
        return {'visualization_summary': None}