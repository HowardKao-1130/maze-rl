"""Generate constructive datasets from a reviewed backbone plan."""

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

from maze_rl.maze.constructive import (
    ConstructiveConfig,
    parse_decoration_recipe_weights,
)
from maze_rl.maze.constructive_plan import (
    generate_constructive_split_from_plan,
    load_constructive_plan,
)
from maze_rl.maze.difficulty import DifficultySplit, parse_bucket_quotas


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate exact datasets from a reviewed constructive plan."
    )
    parser.add_argument("--plan", type=Path, required=True, help="Plan JSON file.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--pair-quotas", type=Path, help="Optional reviewed allocation JSON.")
    parser.add_argument("--bucket-quotas", metavar="SPLIT=SPEC", action="append", required=True)
    parser.add_argument("--decoration-mode", choices=("none", "independent", "regions", "both"), default="both")
    parser.add_argument("--decoration-recipe-weights")
    parser.add_argument("--decoration-open-probability", type=float, default=0.25)
    parser.add_argument("--decoration-open-probability-min", type=float)
    parser.add_argument("--decoration-open-probability-max", type=float)
    parser.add_argument("--region-growth-probability", type=float, default=0.35)
    parser.add_argument("--region-growth-probability-min", type=float)
    parser.add_argument("--region-growth-probability-max", type=float)
    parser.add_argument("--region-attempts", type=int, default=24)
    parser.add_argument("--region-attempts-min", type=int)
    parser.add_argument("--region-attempts-max", type=int)
    parser.add_argument("--max-region-size", type=int, default=12)
    parser.add_argument("--max-region-size-min", type=int)
    parser.add_argument("--max-region-size-max", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-task-attempts", type=int, default=100_000)
    args = parser.parse_args()

    split_specs: dict[str, dict[str, int]] = {}
    for item in args.bucket_quotas:
        if "=" not in item:
            parser.error("Use SPLIT=BUCKET_SPEC, for example train=0=100,6+=20.")
        split, spec = item.split("=", 1)
        try:
            split_specs[split.strip()] = parse_bucket_quotas(spec)
        except ValueError as error:
            parser.error(str(error))
    args.split_quotas = split_specs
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
    plan = load_constructive_plan(args.plan)
    allocations = {}
    if args.pair_quotas is not None:
        allocations = json.loads(args.pair_quotas.read_text(encoding="utf-8"))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "generator": "constructive_from_reviewed_plan",
        "plan": str(args.plan),
        "height": plan.height,
        "width": plan.width,
        "master_seed": args.seed,
        "splits": {},
    }
    for split_index, (split_name, quotas) in enumerate(args.split_quotas.items()):
        print(f"Generating {split_name} split: {quotas}", flush=True)

        def progress(event: dict[str, object]) -> None:
            print(
                f"  tasks={event['tasks']}/{event['target_tasks']} "
                f"attempts={event['attempts']} "
                f"bucket={event['bucket']} "
                f"O={event['opposing']}|D={event['distance']}",
                end="\r",
                flush=True,
            )

        split = generate_constructive_split_from_plan(
            plan=plan,
            bucket_quotas=quotas,
            pair_quotas=allocations.get(split_name),
            seed=args.seed + split_index,
            max_task_attempts=args.max_task_attempts,
            config=ConstructiveConfig(
                decoration_mode=args.decoration_mode,
                decoration_recipe_weights=(
                    parse_decoration_recipe_weights(args.decoration_recipe_weights)
                    if args.decoration_recipe_weights
                    else None
                ),
                decoration_open_probability=args.decoration_open_probability,
                decoration_open_probability_min=args.decoration_open_probability_min,
                decoration_open_probability_max=args.decoration_open_probability_max,
                region_growth_probability=args.region_growth_probability,
                region_growth_probability_min=args.region_growth_probability_min,
                region_growth_probability_max=args.region_growth_probability_max,
                region_attempts=args.region_attempts,
                region_attempts_min=args.region_attempts_min,
                region_attempts_max=args.region_attempts_max,
                max_region_size=args.max_region_size,
                max_region_size_min=args.max_region_size_min,
                max_region_size_max=args.max_region_size_max,
            ),
            progress_callback=progress,
        )
        print()
        _save_split(args.output_dir / f"{split_name}.npz", split)
        metadata["splits"][split_name] = split.metadata

    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Wrote dataset to {args.output_dir}")


if __name__ == "__main__":
    main()

