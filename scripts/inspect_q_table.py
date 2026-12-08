"""Inspect a tabular checkpoint from one exact training run."""

from __future__ import annotations

import argparse
from collections import Counter
import pickle
from pathlib import Path

from scripts.run_layout import run_checkpoint_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect the Q-table stored in a tabular run."
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Exact manifest-backed tabular run directory.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoint_path = run_checkpoint_path(args.run_dir, "q_learning")
    if not checkpoint_path.is_file():
        raise SystemExit(f"Checkpoint not found: {checkpoint_path}")

    with checkpoint_path.open("rb") as file:
        checkpoint = pickle.load(file)

    q = checkpoint["q"]
    print("algorithm:", checkpoint["algorithm"])
    print("q states:", len(q))

    state_lengths = Counter(len(state) for state in q)
    layout_counts = Counter(state[0] for state in q)
    print("state shapes:", dict(state_lengths))
    print("distinct layouts:", len(layout_counts))

    for layout_index, count in layout_counts.most_common(20):
        print(f"layout {layout_index}: {count} states")

    print()
    print("sample q values:")
    for state, values in list(q.items())[:50]:
        print(state, values)


if __name__ == "__main__":
    main()
