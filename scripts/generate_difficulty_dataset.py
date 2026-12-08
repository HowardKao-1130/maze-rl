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
from maze_rl.maze.constructive import (
    ConstructiveConfig,
    generate_constructive_split,
    parse_decoration_recipe_weights,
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
        "--generation-mode",
        choices=("random", "constructive"),
        default="random",
        help=(
            "Use random quota sampling or construct exact backbones. "
            "Constructive mode emits one task per layout."
        ),
    )
    parser.add_argument(
        "--decoration-mode",
        choices=("none", "independent", "regions", "both"),
        default="both",
        help="Non-backbone decoration mode for constructive generation.",
    )
    parser.add_argument(
        "--decoration-recipe-weights",
        help=(
            "Optional per-variant recipe odds, for example "
            "none=0.1,independent=0.25,regions=0.25,both=0.4."
        ),
    )
    parser.add_argument(
        "--decoration-open-probability",
        type=float,
        default=0.25,
        help="Proposal probability for independent non-backbone cells.",
    )
    parser.add_argument("--decoration-open-probability-min", type=float)
    parser.add_argument("--decoration-open-probability-max", type=float)
    parser.add_argument(
        "--region-growth-probability",
        type=float,
        default=0.35,
        help="Growth probability for connected non-backbone regions.",
    )
    parser.add_argument("--region-growth-probability-min", type=float)
    parser.add_argument("--region-growth-probability-max", type=float)
    parser.add_argument(
        "--region-attempts",
        type=int,
        default=24,
        help="Region proposals attempted per constructive task.",
    )
    parser.add_argument("--region-attempts-min", type=int)
    parser.add_argument("--region-attempts-max", type=int)
    parser.add_argument(
        "--max-region-size",
        type=int,
        default=12,
        help="Maximum cells in one connected region proposal.",
    )
    parser.add_argument("--max-region-size-min", type=int)
    parser.add_argument("--max-region-size-max", type=int)
    parser.add_argument(
        "--endpoint-attempts",
        type=int,
        default=128,
        help="Endpoint pairs tried per constructive template.",
    )
    parser.add_argument(
        "--path-search-budget",
        type=int,
        default=50_000,
        help="Backtracking nodes allowed per constructive path search.",
    )
    parser.add_argument(
        "--template-attempts",
        type=int,
        default=8,
        help="Randomized path attempts per endpoint pair.",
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
        help="Maximum generation attempts per split.",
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
    if args.generation_mode == "constructive" and args.tasks_per_layout != 1:
        raise SystemExit(
            "Constructive mode currently requires --tasks-per-layout 1; "
            "each exact backbone is emitted as one task-specific layout."
        )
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

        def report_progress(message: str) -> None:
            if sys.stdout.isatty():
                # Clear the previous, potentially longer status line before
                # overwriting it. This avoids stale suffixes after counters
                # change from e.g. 1/200 to 1/20.
                print(f"\r\033[K{message}", end="", flush=True)
            else:
                # Preserve every update in redirected logs and CI output.
                print(message, flush=True)

        def progress_callback(event: dict[str, object]) -> None:
            if event.get("phase") == "catalog":
                report_progress(
                    "  catalog "
                    f"bucket={event['bucket']} "
                    f"({event['bucket_index']}/{event['bucket_count']}) "
                    f"O={event['opposing']} "
                    f"({event['opposing_index']}/{event['opposing_count']}) "
                    f"D={event['distance']} "
                    f"({event['distance_index']}/{event['distance_count']})"
                )
                return
            report_progress(
                f"  layouts={event['layouts']} tasks={event['tasks']} "
                f"remaining={event['remaining']}"
            )
        if args.generation_mode == "constructive":
            split = generate_constructive_split(
                bucket_quotas=quotas,
                height=args.height,
                width=args.width,
                seed=args.seed + split_index,
                max_task_attempts=args.max_layout_attempts,
                config=ConstructiveConfig(
                    decoration_mode=args.decoration_mode,
                    decoration_recipe_weights=(
                        parse_decoration_recipe_weights(
                            args.decoration_recipe_weights
                        )
                        if args.decoration_recipe_weights
                        else None
                    ),
                    decoration_open_probability=(
                        args.decoration_open_probability
                    ),
                    decoration_open_probability_min=(
                        args.decoration_open_probability_min
                    ),
                    decoration_open_probability_max=(
                        args.decoration_open_probability_max
                    ),
                    region_growth_probability=args.region_growth_probability,
                    region_growth_probability_min=(
                        args.region_growth_probability_min
                    ),
                    region_growth_probability_max=(
                        args.region_growth_probability_max
                    ),
                    region_attempts=args.region_attempts,
                    region_attempts_min=args.region_attempts_min,
                    region_attempts_max=args.region_attempts_max,
                    max_region_size=args.max_region_size,
                    max_region_size_min=args.max_region_size_min,
                    max_region_size_max=args.max_region_size_max,
                    endpoint_attempts=args.endpoint_attempts,
                    path_search_budget=args.path_search_budget,
                    template_attempts=args.template_attempts,
                ),
                progress_callback=progress_callback,
            )
        else:
            split = generate_difficulty_split(
                bucket_quotas=quotas,
                height=args.height,
                width=args.width,
                wall_probability=args.wall_probability,
                min_path_length=args.min_path_length,
                tasks_per_layout=args.tasks_per_layout,
                seed=args.seed + split_index,
                max_layout_attempts=args.max_layout_attempts,
                progress_callback=progress_callback,
            )
        print()
        _save_split(args.output_dir / f"{split_name}.npz", split)
        metadata["splits"][split_name] = split.metadata

    metadata_path = args.output_dir / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Wrote difficulty dataset to {args.output_dir}")


if __name__ == "__main__":
    main()
