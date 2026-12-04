from pathlib import Path
from typing import Any

import pandas as pd


def save_report(results: dict[str, dict[str, Any]], output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame.from_dict(results, orient="index")
    frame.index.name = "system"
    frame.to_csv(path, encoding="utf-8-sig")
    return path
