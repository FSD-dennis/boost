from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score, mean_absolute_error, mean_squared_error, r2_score



def regression_and_direction_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))

    true_up = (y_true > 0).astype(int)
    pred_up = (y_pred > 0).astype(int)

    directional_acc = float((true_up == pred_up).mean())
    directional_f1 = float(f1_score(true_up, pred_up, zero_division=0))

    return {
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "directional_accuracy": directional_acc,
        "directional_f1": directional_f1,
    }
