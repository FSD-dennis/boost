from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProjectPaths:
    root: Path
    data_dir: Path
    cache_dir: Path
    processed_dir: Path
    outputs_dir: Path


def get_project_root() -> Path:
    # Resolve from this file: src/spy_forecast/utils/paths.py -> project root
    return Path(__file__).resolve().parents[3]


def build_paths() -> ProjectPaths:
    root = get_project_root()
    data_dir = root / "data"
    cache_dir = data_dir / "cache"
    processed_dir = data_dir / "processed"
    outputs_dir = root / "outputs"

    for directory in (data_dir, cache_dir, processed_dir, outputs_dir):
        directory.mkdir(parents=True, exist_ok=True)

    return ProjectPaths(
        root=root,
        data_dir=data_dir,
        cache_dir=cache_dir,
        processed_dir=processed_dir,
        outputs_dir=outputs_dir,
    )
