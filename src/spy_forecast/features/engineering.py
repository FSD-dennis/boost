from __future__ import annotations

import pandas as pd



def build_feature_target_frame(prices: pd.DataFrame, horizon: int) -> pd.DataFrame:
    frame = prices.copy()

    frame["ret_1"] = frame["close"].pct_change(1)

    # Leakage-safe rolling features: these use only current and past data.
    frame["feat_ret_1"] = frame["ret_1"]
    frame["feat_ret_5"] = frame["close"].pct_change(5)
    frame["feat_ret_10"] = frame["close"].pct_change(10)
    frame["feat_vol_20"] = frame["ret_1"].rolling(20).std()
    frame["feat_ma_ratio_5_20"] = frame["close"].rolling(5).mean() / frame["close"].rolling(20).mean()
    frame["feat_ma_ratio_20_60"] = frame["close"].rolling(20).mean() / frame["close"].rolling(60).mean()

    frame["target"] = frame["close"].shift(-horizon) / frame["close"] - 1.0
    frame["label_date"] = frame.index.to_series().shift(-horizon)

    columns = [c for c in frame.columns if c.startswith("feat_")] + ["target", "label_date"]
    out = frame[columns].dropna()

    if not out.index.is_monotonic_increasing:
        raise ValueError("Feature frame index must be increasing.")

    return out
