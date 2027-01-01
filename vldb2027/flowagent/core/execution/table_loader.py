"""Load named table sources for FlowDSL contract inputs."""
from pathlib import Path
from typing import Mapping

import pandas as pd


def load_tables(sources: Mapping[str, str | Path]) -> dict[str, pd.DataFrame]:
    """Read CSV or Excel files into the names used by ``contract.<name>``."""
    tables = {}
    for name, source in sources.items():
        path = Path(source)
        if path.suffix.lower() in {'.xlsx', '.xls'}:
            tables[name] = pd.read_excel(path)
        elif path.suffix.lower() == '.csv':
            tables[name] = pd.read_csv(path)
        else:
            raise ValueError(f'Unsupported table format: {path}')
    return tables
