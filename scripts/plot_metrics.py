from __future__ import annotations

import argparse
from pathlib import Path

from rl_pong.visualize import plot_training_curves


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate static plots from training metrics.")
    parser.add_argument(
        "--metrics",
        type=Path,
        required=True,
        help="Path to the metrics CSV file (e.g., runs/<run>/artifacts/metrics.csv).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Where to store the generated PNG plot.",
    )
    parser.add_argument("--dpi", type=int, default=200, help="Output figure DPI.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    plot_training_curves(args.metrics, args.output, dpi=args.dpi)
    print(f"Saved plot to {args.output}")


if __name__ == "__main__":
    main()
