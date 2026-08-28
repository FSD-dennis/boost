from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd



def plot_pred_vs_actual(index: pd.DatetimeIndex, y_true: np.ndarray, y_pred: np.ndarray, out_path: Path, title: str) -> None:
    plt.figure(figsize=(12, 5))
    plt.plot(index, y_true, label="Actual", linewidth=1.0)
    plt.plot(index, y_pred, label="Predicted", linewidth=1.0)
    plt.title(title)
    plt.xlabel("Date")
    plt.ylabel("10-day return")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()



def plot_model_comparison(
    index: pd.DatetimeIndex,
    y_true: np.ndarray,
    y_pred_xgb: np.ndarray,
    y_pred_lstm: np.ndarray,
    out_path: Path,
) -> None:
    plt.figure(figsize=(12, 5))
    plt.plot(index, y_true, label="Actual", linewidth=1.0, alpha=0.9)
    plt.plot(index, y_pred_xgb, label="XGBoost", linewidth=1.0)
    plt.plot(index, y_pred_lstm, label="LSTM", linewidth=1.0)
    plt.title("SPY 10-Day Return Forecast: Model Comparison")
    plt.xlabel("Date")
    plt.ylabel("10-day return")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
