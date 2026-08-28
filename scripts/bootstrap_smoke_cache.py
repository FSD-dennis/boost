from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from spy_forecast.utils.paths import build_paths
from spy_forecast.utils.reproducibility import set_global_seed



def build_synthetic_spy_like_frame(start: str, end: str, seed: int = 42) -> pd.DataFrame:
    set_global_seed(seed)

    idx = pd.date_range(start=start, end=end, freq="B")
    n = len(idx)

    # Low-vol random walk with drift for deterministic smoke data.
    daily_ret = np.random.normal(loc=0.00025, scale=0.008, size=n)
    close = 100.0 * np.cumprod(1.0 + daily_ret)

    open_px = close * (1.0 + np.random.normal(0.0, 0.001, size=n))
    high = np.maximum(open_px, close) * (1.0 + np.abs(np.random.normal(0.0, 0.002, size=n)))
    low = np.minimum(open_px, close) * (1.0 - np.abs(np.random.normal(0.0, 0.002, size=n)))
    volume = np.random.randint(50_000_000, 150_000_000, size=n)

    return pd.DataFrame(
        {
            "open": open_px,
            "high": high,
            "low": low,
            "close": close,
            "adj_close": close,
            "volume": volume,
        },
        index=idx,
    )



def main() -> None:
    paths = build_paths()
    cache_path = paths.root / "data/cache/spy_2021_2023.parquet"

    if cache_path.exists():
        print(f"Cache already exists: {cache_path}")
        return

    frame = build_synthetic_spy_like_frame("2021-01-01", "2023-12-31", seed=42)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache_path)
    print(f"Created smoke cache: {cache_path}")


if __name__ == "__main__":
    main()
