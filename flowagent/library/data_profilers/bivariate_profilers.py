"""
双变量分析算子: 负责探测不同数据列之间的关系特性。
"""
import pandas as pd
from scipy import stats
from typing import Dict

def detect_linear_tendency(col1: pd.Series, col2: pd.Series, threshold: float = 0.3) -> Dict:
    """探测两个连续变量之间是否存在线性趋势。"""
    if not pd.api.types.is_numeric_dtype(col1) or not pd.api.types.is_numeric_dtype(col2):
        return {'has_linear_relationship': None}
    
    r_value, _ = stats.pearsonr(col1.dropna(), col2.dropna())
    return {'has_linear_relationship': abs(r_value) > threshold}

def detect_monotonic_tendency(col1: pd.Series, col2: pd.Series, threshold: float = 0.3) -> Dict:
    """探测两个变量之间是否存在单调趋势。"""
    try:
        rho, _ = stats.spearmanr(col1.dropna(), col2.dropna())
        return {'has_monotonic_relationship': abs(rho) > threshold}
    except Exception:
        return {'has_monotonic_relationship': None}

def test_homoscedasticity(group_col: pd.Series, value_col: pd.Series, alpha: float = 0.05) -> Dict:
    """检验方差齐性 (Levene检验)。"""
    groups = [value_col[group_col == g] for g in group_col.unique()]
    if len(groups) < 2:
        return {'has_equal_variances': None, 'levene_p_value': None}
        
    _, p_value = stats.levene(*groups)
    return {'has_equal_variances': p_value > alpha, 'levene_p_value': round(p_value, 4)}

def test_categorical_independence(col1: pd.Series, col2: pd.Series, alpha: float = 0.05) -> Dict:
    """检验分类变量的独立性 (卡方检验)。"""
    contingency_table = pd.crosstab(col1, col2)
    _, p_value, _, _ = stats.chi2_contingency(contingency_table)
    return {'are_independent': p_value > alpha, 'chi2_p_value': round(p_value, 4)}