from __future__ import annotations

import numpy as np
import pandas as pd

from spy_forecast.eval.metrics import regression_and_direction_metrics


CALENDAR_ERAS = [
    ("2005-2009", "2005-01-01", "2009-12-31"),
    ("2010-2014", "2010-01-01", "2014-12-31"),
    ("2015-2019", "2015-01-01", "2019-12-31"),
    ("2020-2022", "2020-01-01", "2022-12-31"),
    ("2023-2025", "2023-01-01", "2025-12-31"),
]



def by_volatility_bucket(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    vol_feature: np.ndarray,
) -> dict[str, dict[str, float]]:
    vol = np.asarray(vol_feature)
    q1, q2 = np.quantile(vol, [0.33, 0.66])

    buckets = {
        "low_vol": vol <= q1,
        "mid_vol": (vol > q1) & (vol <= q2),
        "high_vol": vol > q2,
    }

    out: dict[str, dict[str, float]] = {}
    for name, mask in buckets.items():
        if mask.sum() == 0:
            continue
        out[name] = regression_and_direction_metrics(y_true[mask], y_pred[mask])
    return out



def by_calendar_era(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    index: pd.DatetimeIndex,
) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}

    for era_name, start, end in CALENDAR_ERAS:
        mask = (index >= pd.Timestamp(start)) & (index <= pd.Timestamp(end))
        if int(mask.sum()) == 0:
            continue
        out[era_name] = regression_and_direction_metrics(y_true[mask], y_pred[mask])

    return out
