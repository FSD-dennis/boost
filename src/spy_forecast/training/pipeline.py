from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from spy_forecast.config import ExperimentConfig, load_config
from spy_forecast.data.loader import load_prices_cache_first
from spy_forecast.data.preprocess import handle_missing_values, make_sequences, prepare_tabular_data
from spy_forecast.data.split import split_chronologically
from spy_forecast.eval.metrics import regression_and_direction_metrics
from spy_forecast.eval.regimes import by_calendar_era, by_volatility_bucket
from spy_forecast.features.engineering import build_feature_target_frame
from spy_forecast.models.lstm_model import LSTMModel
from spy_forecast.models.xgb_model import XGBoostModel
from spy_forecast.reporting.plots import plot_model_comparison, plot_pred_vs_actual
from spy_forecast.reporting.save_artifacts import (
    ensure_output_dirs,
    save_json,
    save_lstm_model,
    save_predictions,
    save_xgb_model,
)
from spy_forecast.utils.paths import build_paths
from spy_forecast.utils.reproducibility import set_global_seed


@dataclass
class ExperimentOutputs:
    config: ExperimentConfig
    summary: dict



def run_experiment(config_path: Path) -> ExperimentOutputs:
    cfg = load_config(config_path)
    set_global_seed(cfg.run.seed)

    paths = build_paths()
    out_dirs = ensure_output_dirs(paths.root / cfg.run.output_dir)

    prices = load_prices_cache_first(cfg.data, paths.root)
    prices = handle_missing_values(prices, cfg.preprocess.missing_strategy)

    feature_frame = build_feature_target_frame(prices, cfg.features.horizon)
    train_df, val_df, test_df = split_chronologically(feature_frame, cfg.split)

    tab = prepare_tabular_data(train_df, val_df, test_df, scale=cfg.preprocess.scale)

    xgb = XGBoostModel(cfg.xgboost, seed=cfg.run.seed)
    xgb.fit(tab.X_train, tab.y_train, tab.X_val, tab.y_val)
    xgb_test_pred = xgb.predict(tab.X_test)

    seq_train_x, seq_train_y, _ = make_sequences(tab.X_train, tab.y_train, tab.idx_train, cfg.features.lookback)
    seq_val_x, seq_val_y, _ = make_sequences(tab.X_val, tab.y_val, tab.idx_val, cfg.features.lookback)
    seq_test_x, seq_test_y, seq_test_idx = make_sequences(tab.X_test, tab.y_test, tab.idx_test, cfg.features.lookback)

    lstm = LSTMModel(cfg.lstm, input_size=tab.X_train.shape[1])
    lstm.fit(seq_train_x, seq_train_y, seq_val_x, seq_val_y)
    lstm_test_pred = lstm.predict(seq_test_x)

    # Align XGBoost test predictions to the LSTM test sequence index.
    xgb_aligned = xgb_test_pred[cfg.features.lookback - 1 :]
    y_test_aligned = seq_test_y

    metrics_xgb = regression_and_direction_metrics(y_test_aligned, xgb_aligned)
    metrics_lstm = regression_and_direction_metrics(y_test_aligned, lstm_test_pred)

    vol_feature = test_df["feat_vol_20"].to_numpy(dtype=float)[cfg.features.lookback - 1 :]

    regimes = {
        "xgboost": {
            "volatility": by_volatility_bucket(y_test_aligned, xgb_aligned, vol_feature),
            "calendar": by_calendar_era(y_test_aligned, xgb_aligned, seq_test_idx),
        },
        "lstm": {
            "volatility": by_volatility_bucket(y_test_aligned, lstm_test_pred, vol_feature),
            "calendar": by_calendar_era(y_test_aligned, lstm_test_pred, seq_test_idx),
        },
    }

    summary = {
        "run_name": cfg.run.name,
        "seed": cfg.run.seed,
        "xgboost_test": metrics_xgb,
        "lstm_test": metrics_lstm,
        "regimes": regimes,
    }

    save_json(summary, out_dirs["metrics"] / "summary.json")
    save_predictions(seq_test_idx, y_test_aligned, xgb_aligned, out_dirs["predictions"] / "xgboost_test.csv")
    save_predictions(seq_test_idx, y_test_aligned, lstm_test_pred, out_dirs["predictions"] / "lstm_test.csv")

    save_xgb_model(xgb.model, out_dirs["models"] / "xgboost.json")
    save_lstm_model(lstm.net.state_dict(), out_dirs["models"] / "lstm.pt")

    plot_pred_vs_actual(
        seq_test_idx,
        y_test_aligned,
        xgb_aligned,
        out_dirs["plots"] / "pred_vs_actual_xgboost.png",
        title="XGBoost: Predicted vs Actual 10-Day Returns",
    )
    plot_pred_vs_actual(
        seq_test_idx,
        y_test_aligned,
        lstm_test_pred,
        out_dirs["plots"] / "pred_vs_actual_lstm.png",
        title="LSTM: Predicted vs Actual 10-Day Returns",
    )
    plot_model_comparison(
        seq_test_idx,
        y_test_aligned,
        xgb_aligned,
        lstm_test_pred,
        out_dirs["plots"] / "pred_vs_actual.png",
    )

    save_json({"config_path": str(config_path)}, out_dirs["metrics"] / "run_metadata.json")

    return ExperimentOutputs(config=cfg, summary=summary)
