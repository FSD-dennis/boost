from __future__ import annotations

from pathlib import Path

from spy_forecast.training.pipeline import run_experiment



def main() -> None:
    config = Path("configs/smoke.yaml")
    outputs = run_experiment(config)
    print("Smoke run complete.")
    print(outputs.summary)


if __name__ == "__main__":
    main()
