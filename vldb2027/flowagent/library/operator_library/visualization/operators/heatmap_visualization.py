from typing import Any, Dict

import pandas as pd


def execute(df: pd.DataFrame, title: str = "Heatmap", cmap: str = "viridis") -> Dict[str, Any]:
    if df is None:
        raise ValueError("heatmap_visualization requires an input DataFrame")

    payload = {
        "chart_type": "heatmap",
        "title": title,
        "cmap": cmap,
        "index": [str(item) for item in df.index.tolist()],
        "columns": [str(item) for item in df.columns.tolist()],
        "data": df.fillna("").values.tolist(),
    }
    return {"out_1": payload}
