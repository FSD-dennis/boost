from __future__ import annotations

import pandas as pd

from spy_forecast.config import SplitConfig



def split_chronologically(frame: pd.DataFrame, split_cfg: SplitConfig) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_end = pd.Timestamp(split_cfg.train_end)
    val_end = pd.Timestamp(split_cfg.val_end)
    test_end = pd.Timestamp(split_cfg.test_end)

    if not (train_end < val_end < test_end):
        raise ValueError("Expected train_end < val_end < test_end")

    train = frame[(frame.index <= train_end) & (frame["label_date"] <= train_end)]
    val = frame[(frame.index > train_end) & (frame.index <= val_end) & (frame["label_date"] <= val_end)]
    test = frame[(frame.index > val_end) & (frame.index <= test_end) & (frame["label_date"] <= test_end)]

    if train.empty or val.empty or test.empty:
        raise ValueError("One of train/val/test splits is empty.")

    # Remove non-model columns after anti-leakage filtering.
    train = train.drop(columns=["label_date"])
    val = val.drop(columns=["label_date"])
    test = test.drop(columns=["label_date"])

    return train, val, test
