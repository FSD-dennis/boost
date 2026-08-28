from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch



def ensure_output_dirs(base_dir: Path) -> dict[str, Path]:
    directories = {
        "base": base_dir,
        "models": base_dir / "models",
        "metrics": base_dir / "metrics",
        "plots": base_dir / "plots",
        "predictions": base_dir / "predictions",
    }
    for directory in directories.values():
        directory.mkdir(parents=True, exist_ok=True)
    return directories



def save_json(payload: dict, path: Path) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)



def save_predictions(index: pd.DatetimeIndex, y_true: np.ndarray, y_pred: np.ndarray, path: Path) -> None:
    df = pd.DataFrame({"date": index, "y_true": y_true, "y_pred": y_pred})
    df.to_csv(path, index=False)



def save_xgb_model(model, path: Path) -> None:
    model.save_model(path)



def save_lstm_model(state_dict: dict, path: Path) -> None:
    torch.save(state_dict, path)
