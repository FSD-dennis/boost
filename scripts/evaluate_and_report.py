from __future__ import annotations

import json
from pathlib import Path



def main() -> None:
    summary_path = Path("outputs/full/metrics/summary.json")
    if not summary_path.exists():
        raise FileNotFoundError("Run full training first to create outputs/full/metrics/summary.json")

    with summary_path.open("r", encoding="utf-8") as handle:
        summary = json.load(handle)

    print("Evaluation Summary")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
