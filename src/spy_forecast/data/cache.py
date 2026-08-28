from __future__ import annotations

from pathlib import Path

import pandas as pd



def read_parquet_cache(cache_path: Path) -> pd.DataFrame | None:
    if not cache_path.exists():
        return None
    return pd.read_parquet(cache_path)



def write_parquet_cache(frame: pd.DataFrame, cache_path: Path) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache_path)
