from __future__ import annotations

from pathlib import Path

from spy_forecast.training.pipeline import run_experiment



def main() -> None:
    config = Path("configs/full.yaml")
    outputs = run_experiment(config)
    print("Full training run complete.")
    print(outputs.summary)


if __name__ == "__main__":
    main()
