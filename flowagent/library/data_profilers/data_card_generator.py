# flowagent/library/data_profilers/data_card_generator.py

import pandas as pd
import yaml
import numpy as np
import os
from datetime import datetime
from itertools import combinations
from typing import Dict, Optional
from flowagent.utils.logger import logger

# 引入我们定义的数据加载工具
try:
    from flowagent.utils.data_utils import load_local_table
except ImportError:
    # 兼容没有 utils 的情况
    load_local_table = None

# 导入特征分析算子库
from flowagent.library.data_profilers.global_profilers import *
from flowagent.library.data_profilers.univariate_profilers import *
from flowagent.library.data_profilers.bivariate_profilers import *

# --- Numpy YAML Dumper (保持不变) ---
class NumpySafeDumper(yaml.SafeDumper):
    def represent_numpy_float(self, data):
        return self.represent_float(float(data))
    def represent_numpy_int(self, data):
        return self.represent_int(int(data))
    def represent_numpy_bool(self, data):
        return self.represent_bool(bool(data))

NumpySafeDumper.add_representer(np.float64, NumpySafeDumper.represent_numpy_float)
NumpySafeDumper.add_representer(np.float32, NumpySafeDumper.represent_numpy_float)
NumpySafeDumper.add_representer(np.int64, NumpySafeDumper.represent_numpy_int)
NumpySafeDumper.add_representer(np.int32, NumpySafeDumper.represent_numpy_int)
NumpySafeDumper.add_representer(np.bool_, NumpySafeDumper.represent_numpy_bool)

class DataCardGenerator:
    """
    负责调度特征分析算子，并生成结构化的数据卡片。
    """
    
    def generate(self, df: pd.DataFrame, source_name: str, output_path: Optional[str] = None) -> Dict:
        """
        生成数据卡片
        
        Args:
            df: 输入的 DataFrame
            source_name: 数据源标识 (通常是 table_id)
            output_path: (可选) YAML 文件保存路径。如果不传，则只返回字典，不写文件。
        """
        start_time = datetime.now()

        # === 运行状态统计 ===
        status = "success"
        error_msg = None
        continuous_count = 0
        categorical_count = 0
        relationship_count = 0

        data_card = {
            'metadata': {
                'source_name': source_name,
                'generated_at': start_time.isoformat()
            },
            'global_properties': {},
            'column_properties': [],
            'relationship_properties': []
        }

        # 空数据检查
        if df.empty:
            logger.warning(f"[DataCardGenerator] Input DataFrame is empty for {source_name}")
            return data_card

        try:
            # 1. 全局分析
            data_card['global_properties'].update(get_table_dimensions(df))
            data_card['global_properties'].update(get_memory_usage(df))
            data_card['global_properties'].update(get_duplicate_rows_info(df))

            # 2. 单变量分析
            for col_name in df.columns:
                series = df[col_name]
                col_props = {'name': col_name}
                col_props.update(infer_semantic_type(series))

                if col_props.get('semantic_type') == 'continuous':
                    continuous_count += 1
                else:
                    categorical_count += 1

                stats = {}
                stats.update(calculate_missing_info(series))

                if col_props['semantic_type'] == 'continuous':
                    stats.update(detect_outliers(series))
                    dist_props = {}
                    dist_props.update(test_normality(series))
                    dist_props.update(calculate_distribution_shape(series))
                    stats['distribution'] = dist_props
                    stats.update(generate_distribution_summary(series))

                col_props['statistical_features'] = stats
                data_card['column_properties'].append(col_props)

            # 3. 双变量分析 (仅对前 N 个特征进行两两组合，防止组合爆炸)
            # 限制参与相关性分析的列数，这里简单取前 20 个
            MAX_COLS_FOR_REL = 20
            
            continuous_cols = [c['name'] for c in data_card['column_properties'] if c['semantic_type'] == 'continuous'][:MAX_COLS_FOR_REL]
            categorical_cols = [c['name'] for c in data_card['column_properties'] if c['semantic_type'] == 'categorical'][:MAX_COLS_FOR_REL]

            for col1, col2 in combinations(continuous_cols, 2):
                rel_props = {'columns': [col1, col2]}
                rel_props.update(detect_linear_tendency(df[col1], df[col2]))
                rel_props.update(detect_monotonic_tendency(df[col1], df[col2]))
                data_card['relationship_properties'].append(rel_props)
                relationship_count += 1

            for cat_col in categorical_cols:
                for con_col in continuous_cols:
                    rel_props = {'columns': [cat_col, con_col]}
                    rel_props.update(test_homoscedasticity(df[cat_col], df[con_col]))
                    data_card['relationship_properties'].append(rel_props)
                    relationship_count += 1

            for col1, col2 in combinations(categorical_cols, 2):
                rel_props = {'columns': [col1, col2]}
                rel_props.update(test_categorical_independence(df[col1], df[col2]))
                data_card['relationship_properties'].append(rel_props)
                relationship_count += 1

            # 4. 保存 (如果有路径)
            if output_path:
                os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
                with open(output_path, 'w', encoding='utf-8') as f:
                    yaml.dump(
                        data_card,
                        f,
                        Dumper=NumpySafeDumper,
                        sort_keys=False,
                        allow_unicode=True
                    )
                logger.info(f"[DataCardGenerator] Saved card to {output_path}")

        except Exception as e:
            status = "failed"
            error_msg = str(e)
            logger.error(f"[DataCardGenerator] Failed: {e}", exc_info=True)

        finally:
            cost_ms = int((datetime.now() - start_time).total_seconds() * 1000)
            
            log_parts = [
                "[DataCardGenerator]",
                f"source={source_name}",
                f"rows={df.shape[0]}",
                f"cols={df.shape[1]}",
                f"continuous={continuous_count}",
                f"categorical={categorical_count}",
                f"status={status}",
                f"cost={cost_ms}ms",
            ]
            if error_msg:
                log_parts.append(f"error={error_msg}")
            
            logger.info(" | ".join(log_parts))

        return data_card

# --- 适配后的使用示例 ---
if __name__ == '__main__':
    # 使用新的 utils.data_utils 加载数据
    
    target_file_path = "data/test_ave.csv"  # 数据库中的表名
    
    print(f"Generating Data Card for table: {target_file_path}")
    
    if load_local_table:
        # 1. 从本地加载 (限制 5000 行做全局统计画像，防止大文件爆内存)
        df_sample = load_local_table(table_path=target_file_path, limit=5000)
        
        if not df_sample.empty:
            # 2. 实例化并生成
            generator = DataCardGenerator()
            
            # 使用文件名作为 source_name
            source_name = os.path.basename(target_file_path).split('.')[0]
            output_path = f"logs/cards/{source_name}_card.yaml"
            
            # 输出到 logs 目录
            card = generator.generate(
                df=df_sample,
                source_name=source_name,
                output_path=output_path
            )
            print("Done.")
        else:
            print(f"Table {target_file_path} is empty or load failed.")
    else:
        print("Error: utils.data_utils not found or load_local_table not available.")