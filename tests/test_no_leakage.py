from __future__ import annotations

import pandas as pd

from spy_forecast.config import SplitConfig
from spy_forecast.data.split import split_chronologically



def test_split_enforces_label_boundaries() -> None:
    idx = pd.date_range("2021-01-01", periods=60, freq="B")
    df = pd.DataFrame(
        {
            "feat_ret_1": 0.0,
            "feat_vol_20": 0.0,
            "target": 0.0,
            "label_date": idx,
        },
        index=idx,
    )

    split_cfg = SplitConfig(train_end="2021-02-15", val_end="2021-03-15", test_end="2021-03-31")
    train, val, test = split_chronologically(df, split_cfg)

    assert train.index.max() <= pd.Timestamp("2021-02-15")
    assert val.index.min() > pd.Timestamp("2021-02-15")
    assert val.index.max() <= pd.Timestamp("2021-03-15")
    assert test.index.min() > pd.Timestamp("2021-03-15")
