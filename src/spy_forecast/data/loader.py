from __future__ import annotations

from pathlib import Path

import pandas as pd
import yfinance as yf

from spy_forecast.config import DataConfig
from spy_forecast.data.cache import read_parquet_cache, write_parquet_cache



def _standardize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()

    if isinstance(out.columns, pd.MultiIndex):
        out.columns = out.columns.get_level_values(0)

    rename_map = {
        "Open": "open",
        "High": "high",
        "Low": "low",
        "Close": "close",
        "Adj Close": "adj_close",
        "Volume": "volume",
    }
    out = out.rename(columns=rename_map)

    keep = [c for c in ["open", "high", "low", "close", "adj_close", "volume"] if c in out.columns]
    out = out[keep]

    if "close" not in out.columns and "adj_close" in out.columns:
        out["close"] = out["adj_close"]

    out = out.sort_index()
    out = out[~out.index.duplicated(keep="first")]
    out.index = pd.to_datetime(out.index)

    return out



def _download_prices(cfg: DataConfig) -> pd.DataFrame:
    raw = yf.download(
        tickers=cfg.ticker,
        start=cfg.start_date,
        end=cfg.end_date,
        auto_adjust=True,
        progress=False,
    )
    if raw.empty:
        raise RuntimeError("No data downloaded from yfinance.")
    return _standardize_columns(raw)



def load_prices_cache_first(cfg: DataConfig, root: Path) -> pd.DataFrame:
    cache_path = root / cfg.cache_file

    cached = None if cfg.force_refresh else read_parquet_cache(cache_path)
    if cached is not None and not cached.empty:
        frame = cached
    else:
        frame = _download_prices(cfg)
        write_parquet_cache(frame, cache_path)

    if not isinstance(frame.index, pd.DatetimeIndex):
        frame.index = pd.to_datetime(frame.index)

    frame = frame.sort_index()
    frame = frame[~frame.index.duplicated(keep="first")]
    return frame
