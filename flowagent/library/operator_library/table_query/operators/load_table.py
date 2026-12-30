import os
from typing import Dict

import pandas as pd


def execute(name: str) -> Dict[str, pd.DataFrame]:
    file_path = str(name).strip().strip('"').strip("'")
    candidates = [file_path]
    collapsed = file_path.replace("\\\\", "\\")
    if collapsed not in candidates:
        candidates.append(collapsed)

    resolved_path = None
    for candidate in candidates:
        if os.path.exists(candidate):
            resolved_path = candidate
            break
    if resolved_path is None:
        raise FileNotFoundError(f"CSV file not found: {file_path}")

    try:
        df = pd.read_csv(resolved_path)
    except Exception as exc:
        raise ValueError(f"Failed to read CSV file: {exc}") from exc

    return {"out_1": df}
