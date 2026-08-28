from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


@dataclass
class SplitData:
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    idx_train: pd.DatetimeIndex
    idx_val: pd.DatetimeIndex
    idx_test: pd.DatetimeIndex
    feature_columns: list[str]



def handle_missing_values(frame: pd.DataFrame, strategy: str) -> pd.DataFrame:
    out = frame.copy()
    if strategy == "ffill_bfill":
        out = out.ffill().bfill()
    elif strategy == "drop":
        out = out.dropna()
    else:
        raise ValueError(f"Unsupported missing strategy: {strategy}")

    out = out.dropna()
    return out



def prepare_tabular_data(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    scale: bool,
) -> SplitData:
    feature_cols = [c for c in train_df.columns if c.startswith("feat_")]

    X_train = train_df[feature_cols].to_numpy(dtype=float)
    y_train = train_df["target"].to_numpy(dtype=float)

    X_val = val_df[feature_cols].to_numpy(dtype=float)
    y_val = val_df["target"].to_numpy(dtype=float)

    X_test = test_df[feature_cols].to_numpy(dtype=float)
    y_test = test_df["target"].to_numpy(dtype=float)

    if scale:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_val = scaler.transform(X_val)
        X_test = scaler.transform(X_test)

    return SplitData(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        idx_train=train_df.index,
        idx_val=val_df.index,
        idx_test=test_df.index,
        feature_columns=feature_cols,
    )



def make_sequences(
    X: np.ndarray,
    y: np.ndarray,
    index: pd.DatetimeIndex,
    lookback: int,
) -> tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
    if len(X) < lookback:
        raise ValueError("Not enough rows to build sequences.")

    seq_x: list[np.ndarray] = []
    seq_y: list[float] = []
    seq_idx: list[pd.Timestamp] = []

    for i in range(lookback - 1, len(X)):
        seq_x.append(X[i - lookback + 1 : i + 1])
        seq_y.append(y[i])
        seq_idx.append(index[i])

    return np.array(seq_x, dtype=np.float32), np.array(seq_y, dtype=np.float32), pd.DatetimeIndex(seq_idx)
