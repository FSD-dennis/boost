from __future__ import annotations

import numpy as np
from xgboost import XGBRegressor

from spy_forecast.config import XGBConfig
from spy_forecast.models.base import BaseModel


class XGBoostModel(BaseModel):
    def __init__(self, cfg: XGBConfig, seed: int) -> None:
        self.model = XGBRegressor(
            objective="reg:squarederror",
            n_estimators=cfg.n_estimators,
            max_depth=cfg.max_depth,
            learning_rate=cfg.learning_rate,
            subsample=cfg.subsample,
            colsample_bytree=cfg.colsample_bytree,
            reg_lambda=cfg.reg_lambda,
            random_state=seed,
            n_jobs=4,
        )

    def fit(self, X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray) -> None:
        self.model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)
