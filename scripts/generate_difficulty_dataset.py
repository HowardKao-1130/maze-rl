"""Generate datasets with exact arbitrary goal-opposing-step quotas."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
for import_root in (REPO_ROOT, SRC_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from maze_rl.maze.difficulty import (
    DifficultySplit,
    generate_difficulty_split,
    parse_bucket_quotas,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate maze tasks with exact goal-opposing-step bucket quotas."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory for train.npz, validation.npz, test.npz, and metadata.json.",
    )
    parser.add_argument(
        "--bucket-quotas",
        help=(
            "Default quotas for all splits, for example "
            "0=6000,1-2=2000,3-5=1500,6+=500."
        ),
    )
    parser.add_argument(
        "--train-bucket-quotas",
        help="Training override in bucket=count form.",
    )
    parser.add_argument(
        "--validation-bucket-quotas",
        help="Validation override in bucket=count form.",
    )
    parser.add_argument(
        "--test-bucket-quotas",
        help="Test override in bucket=count form.",
    )
    parser.add_argument("--height", type=int, default=11)
    parser.add_argument("--width", type=int, default=11)
    parser.add_argument("--wall-probability", type=float, default=0.25)
    parser.add_argument("--min-path-length", type=int, default=3)
    parser.add_argument(
        "--tasks-per-layout",
        type=int,
        default=5,
        help="Maximum tasks contributed by one accepted layout.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--max-layout-attempts",
        type=int,
        default=100_000,
        help="Maximum generated layouts attempted per split.",
    )
    args = parser.parse_args()

    default_spec = args.bucket_quotas
    split_specs = {
        "train": args.train_bucket_quotas or default_spec,
        "validation": args.validation_bucket_quotas or default_spec,
        "test": args.test_bucket_quotas or default_spec,
    }
    missing = [split for split, spec in split_specs.items() if not spec]
    if missing:
        parser.error(
            "Provide --bucket-quotas or a per-split quota for: "
            + ", ".join(missing)
        )
    try:
        args.split_quotas = {
            split: parse_bucket_quotas(spec)
            for split, spec in split_specs.items()
        }
    except ValueError as error:
        parser.error(str(error))
    return args


def _save_split(path: Path, split: DifficultySplit) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        layouts=split.layouts,
        seeds=split.seeds,
        layout_indices=split.layout_indices,
        starts=split.starts,
        goals=split.goals,
        optimal_path_lengths=split.optimal_path_lengths,
        opposing_steps=split.opposing_steps,
        opposing_fractions=split.opposing_fractions,
        difficulty_buckets=split.bucket_labels,
    )


def main() -> None:
    args = _parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "generator": "goal_opposing_step_quota",
        "height": args.height,
        "width": args.width,
        "wall_probability": args.wall_probability,
        "min_path_length": args.min_path_length,
        "master_seed": args.seed,
        "tasks_per_layout_max": args.tasks_per_layout,
        "splits": {},
    }

    for split_index, (split_name, quotas) in enumerate(args.split_quotas.items()):
        print(f"Generating {split_name} split: {quotas}", flush=True)
        split = generate_difficulty_split(
            bucket_quotas=quotas,
            height=args.height,
            width=args.width,
            wall_probability=args.wall_probability,
            min_path_length=args.min_path_length,
            tasks_per_layout=args.tasks_per_layout,
            seed=args.seed + split_index,
            max_layout_attempts=args.max_layout_attempts,
            progress_callback=lambda event: print(
                f"  layouts={event['layouts']} tasks={event['tasks']} "
                f"remaining={event['remaining']}",
                end="\r",
                flush=True,
            ),
        )
        print()
        _save_split(args.output_dir / f"{split_name}.npz", split)
        metadata["splits"][split_name] = split.metadata

    metadata_path = args.output_dir / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Wrote difficulty dataset to {args.output_dir}")


if __name__ == "__main__":
    main()
