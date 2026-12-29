#!/usr/bin/env python3
"""Read a saved student history, including the archived class runs."""

import argparse
import json
from pathlib import Path


def monitor_training(output_dir: str | Path = "runs/student_distill_resnet50") -> None:
    folder = Path(output_dir)
    history = json.loads((folder / "history.json").read_text(encoding="utf-8"))
    if not history:
        raise ValueError("The training history contains no completed epochs.")

    latest = history[-1]
    print(f"{folder}   |   latest epoch {latest['epoch']}")
    print(f"{'Loss':<20} {'Train':>11} {'Validation':>11}")
    for key, value in latest["train"].items():
        print(f"{key:<20} {value:>11.6f} {latest['val'][key]:>11.6f}")

    minimum = min(history, key=lambda row: row["val"]["det"])
    print(f"\nLowest validation detection loss {minimum['val']['det']:.6f} at epoch {minimum['epoch']}.")
    print("The trainer selects best.pt using rolling F1. The loss history does not record F1.")
    if (folder / "best.pt").is_file():
        print(f"Saved checkpoint {folder / 'best.pt'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "output_dir", nargs="?", type=Path, default=Path("runs/student_distill_resnet50"),
        help="A directory containing history.json, for example results/student_distill_resnet50",
    )
    try:
        monitor_training(parser.parse_args().output_dir)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Cannot read training history. {error}\n")
