"""Build a human-reviewable constructive maze backbone plan."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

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
    build_constructive_plan,
    default_pair_quotas,
    save_constructive_plan,
)
from maze_rl.maze.difficulty import parse_bucket_quotas


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Search constructive maze backbones and write a reviewable plan."
        )
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output prefix for plan.json and plan.npz.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Checkpoint prefix; defaults to <output>-checkpoint.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from the checkpoint instead of starting over.",
    )
    parser.add_argument(
        "--bucket-quotas",
        action="append",
        required=True,
        metavar="SPLIT=SPEC",
        help=(
            "Split quotas used to collect requested buckets, for example "
            "train=0=100,1-2=100,6+=100. Repeat for validation/test."
        ),
    )
    parser.add_argument("--height", type=int, default=11)
    parser.add_argument("--width", type=int, default=11)
    parser.add_argument("--backbones-per-pair", type=int, default=4)
    parser.add_argument(
        "--candidate-attempts-per-pair",
        type=int,
        default=32,
        help="Maximum randomized backbone candidates searched per pair.",
    )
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
    parser.add_argument("--endpoint-attempts", type=int, default=128)
    parser.add_argument("--path-search-budget", type=int, default=50_000)
    parser.add_argument("--template-attempts", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    split_specs: dict[str, dict[str, int]] = {}
    for item in args.bucket_quotas:
        if "=" not in item:
            parser.error("Use SPLIT=BUCKET_SPEC, for example train=0=100,6+=20.")
        split, spec = item.split("=", 1)
        if not split.strip():
            parser.error("Split name cannot be empty.")
        try:
            split_specs[split.strip()] = parse_bucket_quotas(spec)
        except ValueError as error:
            parser.error(str(error))
    args.split_quotas = split_specs
    return args


def main() -> None:
    args = _parse_args()
    checkpoint = args.checkpoint or args.output.with_name(
        f"{args.output.stem}-checkpoint"
    )
    checkpoint_json = checkpoint.with_suffix(".json")
    if checkpoint_json.exists() and not args.resume:
        raise SystemExit(
            f"Checkpoint already exists: {checkpoint_json}. Use --resume "
            "or choose a new --output/--checkpoint prefix."
        )
    bucket_labels = list(
        dict.fromkeys(
            label
            for quotas in args.split_quotas.values()
            for label in quotas
        )
    )

    progress_state: dict[str, object] = {
        "bucket": None,
        "rows": {},
        "rendered_lines": 0,
        "active": None,
    }

    def render_bucket(*, full: bool = False) -> None:
        bucket = progress_state["bucket"]
        rows = progress_state["rows"]
        if bucket is None:
            return
        row_values = list(rows.values())
        completed = sum(row["status"] != "pending" for row in row_values)
        active = progress_state["active"]
        active_text = ""
        if active is not None:
            active_text = (
                f" active=O={active['opposing']}|D={active['distance']}"
                f" attempt={active['attempt']}/{active['attempt_count']}"
            )
        lines = [
            f"bucket={bucket} pairs={completed}/{len(row_values)}{active_text}"
        ]
        for (opposing, distance), row in rows.items():
            lines.append(
                f"  O={opposing}|D={distance} "
                f"backbones={row['verified']}/{row['requested']} "
                f"attempts={row['attempt']}/{row['attempt_count']} "
                f"duplicates={row['duplicates']} status={row['status']}"
            )
        if sys.stdout.isatty():
            rendered_lines = int(progress_state["rendered_lines"])
            if rendered_lines:
                print(f"\033[{rendered_lines}A", end="")
            for line in lines:
                print(f"\033[2K{line}")
            progress_state["rendered_lines"] = len(lines)
        elif full:
            print("\n".join(lines), flush=True)

    def progress(event: dict[str, object]) -> None:
        phase = event.get("phase")
        if phase == "plan_bucket_start":
            rows = {}
            distances_by_opposing = event["distances_by_opposing"]
            for opposing in event["opposing_values"]:
                for distance in distances_by_opposing[str(opposing)]:
                    rows[(int(opposing), int(distance))] = {
                        "verified": 0,
                        "requested": int(event["requested_backbones"]),
                        "attempt": 0,
                        "attempt_count": int(event["candidate_attempts"]),
                        "duplicates": 0,
                        "status": "pending",
                    }
            for record in event["completed_pairs"]:
                row = rows[
                    (
                        int(record["opposing_steps"]),
                        int(record["manhattan_distance"]),
                    )
                ]
                row.update(
                    verified=int(record["verified_backbones"]),
                    attempt=int(record.get("attempts_used", 0)),
                    duplicates=int(record["duplicate_backbones"]),
                    status=str(record["status"]),
                )
            progress_state.update(
                bucket=event["bucket"],
                rows=rows,
                rendered_lines=0,
                active=None,
            )
            render_bucket(full=True)
            return
        if phase in {"plan", "plan_pair_complete"}:
            key = (int(event["opposing"]), int(event["distance"]))
            row = progress_state["rows"].get(key)
            if row is None:
                return
            row.update(
                verified=int(event["verified_backbones"]),
                attempt=int(event["attempt"]),
                attempt_count=int(event["attempt_count"]),
            )
            if phase == "plan_pair_complete":
                row.update(
                    duplicates=int(event["duplicate_backbones"]),
                    status=str(event["status"]),
                )
                progress_state["active"] = None
                if not sys.stdout.isatty():
                    print(
                        f"  O={key[0]}|D={key[1]} "
                        f"backbones={row['verified']}/{row['requested']} "
                        f"attempts={row['attempt']}/{row['attempt_count']} "
                        f"duplicates={row['duplicates']} status={row['status']}",
                        flush=True,
                    )
            else:
                progress_state["active"] = event
            render_bucket()
            return
        if phase == "plan_bucket_complete":
            render_bucket(full=True)
            if sys.stdout.isatty():
                print()
            progress_state["rendered_lines"] = 0
            progress_state["active"] = None

    plan = build_constructive_plan(
        bucket_labels=bucket_labels,
        height=args.height,
        width=args.width,
        seed=args.seed,
        backbones_per_pair=args.backbones_per_pair,
        candidate_attempts_per_pair=args.candidate_attempts_per_pair,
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
            endpoint_attempts=args.endpoint_attempts,
            path_search_budget=args.path_search_budget,
            template_attempts=args.template_attempts,
        ),
        progress_callback=progress,
        checkpoint_path=checkpoint,
        resume=args.resume,
    )
    print()
    json_path, npz_path = save_constructive_plan(plan, args.output)
    print(f"pairs: {plan.pair_count}")
    print(f"verified backbones: {plan.backbone_count}")
    print(f"plan_json: {json_path}")
    print(f"plan_npz: {npz_path}")
    print(f"checkpoint_json: {checkpoint.with_suffix('.json')}")
    print(f"checkpoint_complete: {plan.metadata.get('checkpoint', {}).get('complete', False)}")
    allocation_path = args.output.with_name(
        f"{args.output.stem}_pair_quotas.json"
    )
    allocation = {}
    allocation_warnings = []
    for split, quotas in args.split_quotas.items():
        try:
            allocation[split] = default_pair_quotas(plan, quotas)
        except ValueError as error:
            allocation[split] = {}
            allocation_warnings.append(f"{split}: {error}")
    allocation_path.write_text(
        json.dumps(allocation, indent=2) + "\n", encoding="utf-8"
    )
    print(f"pair_quotas_template: {allocation_path}")
    for warning in allocation_warnings:
        print(f"allocation_warning: {warning}")


if __name__ == "__main__":
    main()

