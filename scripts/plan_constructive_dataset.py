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
        "active_key": None,
        "last_completed_opposing": None,
        "opposing_width": 1,
        "distance_width": 1,
    }

    def render_row(
        event: dict[str, object],
        status: str,
        *,
        complete: bool = False,
    ) -> None:
        opposing = int(event["opposing"])
        distance = int(event["distance"])
        key = (opposing, distance)
        opposing_text = str(opposing).rjust(
            int(progress_state["opposing_width"])
        )
        distance_text = str(distance).rjust(
            int(progress_state["distance_width"])
        )
        if (
            progress_state["last_completed_opposing"] is not None
            and progress_state["last_completed_opposing"] != opposing
        ):
            separator = True
        else:
            separator = False
        if progress_state["active_key"] is not None and (
            progress_state["active_key"] != key
        ):
            separator = (
                progress_state["last_completed_opposing"] != opposing
            )
            if sys.stdout.isatty():
                print()
        if separator and sys.stdout.isatty():
            print()
        continuation = (
            progress_state["last_completed_opposing"] == opposing
            and (
                progress_state["active_key"] is None
                or not sys.stdout.isatty()
            )
        )
        if continuation:
            prefix = " " * (4 + int(progress_state["opposing_width"]))
        else:
            prefix = f"  O={opposing_text}"
        line = (
            f"{prefix}|D={distance_text} "
            f"backbones={event['verified_backbones']}/"
            f"{event['requested_backbones']} "
            f"status={status} "
            f"({event.get('search_budget_percent', 0.0):.1f}%)"
        )
        if sys.stdout.isatty():
            print(f"\r\033[K{line}", end="", flush=True)
            if complete:
                print()
        elif status != "searching":
            if separator:
                print()
            print(line, flush=True)
        if complete:
            progress_state["active_key"] = None
            progress_state["last_completed_opposing"] = opposing
        else:
            progress_state["active_key"] = key

    def progress(event: dict[str, object]) -> None:
        phase = event.get("phase")
        if phase == "plan_bucket_start":
            if progress_state["bucket"] is not None and sys.stdout.isatty():
                if progress_state["active_key"] is not None:
                    print()
                print()
            progress_state["bucket"] = event["bucket"]
            progress_state["active_key"] = None
            progress_state["last_completed_opposing"] = None
            opposing_values = [int(value) for value in event["opposing_values"]]
            distances_by_opposing = event["distances_by_opposing"]
            progress_state["opposing_width"] = max(
                (len(str(value)) for value in opposing_values),
                default=1,
            )
            progress_state["distance_width"] = max(
                (
                    len(str(distance))
                    for distances in distances_by_opposing.values()
                    for distance in distances
                ),
                default=1,
            )
            print(f"bucket={event['bucket']}", flush=True)
            completed_pairs = event["completed_pairs"]
            for record in completed_pairs:
                opposing = int(record["opposing_steps"])
                status = str(record["status"])
                attempts_used = record.get("attempts_used")
                if attempts_used is None:
                    attempts_used = record["candidate_attempts"]
                render_row(
                    {
                        "opposing": opposing,
                        "distance": record["manhattan_distance"],
                        "verified_backbones": record["verified_backbones"],
                        "requested_backbones": record["requested_backbones"],
                        "attempt": attempts_used,
                        "attempt_count": record["candidate_attempts"],
                        "search_budget_percent": 100.0,
                    },
                    status,
                    complete=True,
                )
            return
        if phase in {"plan", "plan_pair_complete"}:
            status = "complete" if phase == "plan_pair_complete" else "searching"
            if phase == "plan_pair_complete":
                status = str(event["status"])
            render_row(
                event,
                status,
                complete=phase == "plan_pair_complete",
            )
            return
        if phase == "plan_bucket_complete":
            if sys.stdout.isatty() and progress_state["active_key"] is not None:
                print()
            progress_state["active_key"] = None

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

