from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class RunConfig:
    name: str
    seed: int
    output_dir: str


@dataclass(frozen=True)
class DataConfig:
    ticker: str
    start_date: str
    end_date: str
    cache_file: str
    force_refresh: bool


@dataclass(frozen=True)
class SplitConfig:
    train_end: str
    val_end: str
    test_end: str


@dataclass(frozen=True)
class FeatureConfig:
    lookback: int
    horizon: int


@dataclass(frozen=True)
class PreprocessConfig:
    missing_strategy: str
    scale: bool


@dataclass(frozen=True)
class XGBConfig:
    n_estimators: int
    max_depth: int
    learning_rate: float
    subsample: float
    colsample_bytree: float
    reg_lambda: float


@dataclass(frozen=True)
class LSTMConfig:
    hidden_size: int
    num_layers: int
    dropout: float
    learning_rate: float
    batch_size: int
    epochs: int
    patience: int


@dataclass(frozen=True)
class ExperimentConfig:
    run: RunConfig
    data: DataConfig
    split: SplitConfig
    features: FeatureConfig
    preprocess: PreprocessConfig
    xgboost: XGBConfig
    lstm: LSTMConfig



def load_config(config_path: Path) -> ExperimentConfig:
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    return ExperimentConfig(
        run=RunConfig(**raw["run"]),
        data=DataConfig(**raw["data"]),
        split=SplitConfig(**raw["split"]),
        features=FeatureConfig(**raw["features"]),
        preprocess=PreprocessConfig(**raw["preprocess"]),
        xgboost=XGBConfig(**raw["xgboost"]),
        lstm=LSTMConfig(**raw["lstm"]),
    )
