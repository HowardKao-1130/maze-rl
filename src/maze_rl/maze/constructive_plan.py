"""Planning and serialization for constructive maze datasets."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np

from maze_rl.maze.augmentation import canonical_layout_key
from maze_rl.maze.constructive import (
    ConstructiveConfig,
    decorate_constructed_maze,
    _candidate_manhattan_values,
    _candidate_opposing_values,
    _construct_backbone,
)
from maze_rl.maze.difficulty import (
    DifficultyBucket,
    DifficultySplit,
    opposing_fraction,
    opposing_steps,
    parse_bucket_label,
)
from maze_rl.maze.pathfinding import shortest_path_length


Position = tuple[int, int]
PlanProgressCallback = Callable[[dict[str, object]], None]


@dataclass(frozen=True)
class ConstructivePlan:
    """A reviewed collection of verified backbone templates."""

    height: int
    width: int
    seed: int
    bucket_labels: tuple[str, ...]
    pair_records: tuple[dict[str, object], ...]
    layouts: np.ndarray
    starts: np.ndarray
    goals: np.ndarray
    paths: np.ndarray
    path_lengths: np.ndarray
    opposing_steps: np.ndarray
    manhattan_distances: np.ndarray
    metadata: dict[str, object] = field(default_factory=dict)

    @property
    def backbone_count(self) -> int:
        return int(len(self.layouts))

    @property
    def pair_count(self) -> int:
        return len(self.pair_records)


def pair_key(bucket: str, opposing: int, distance: int) -> str:
    """Return the stable human-editable identifier for one ``(O,D)`` pair."""

    return f"{bucket}|O={opposing}|D={distance}"


def _candidate_pairs(
    bucket: DifficultyBucket,
    height: int,
    width: int,
) -> list[tuple[int, int]]:
    return [
        (opposing, distance)
        for opposing in _candidate_opposing_values(bucket, height, width)
        for distance in _candidate_manhattan_values(opposing, height, width)
    ]


def _pack_paths(paths: Sequence[Sequence[Position]]) -> tuple[np.ndarray, np.ndarray]:
    if not paths:
        return (
            np.empty((0, 0, 2), dtype=np.int64),
            np.empty((0,), dtype=np.int64),
        )
    maximum_length = max(len(path) for path in paths)
    packed = np.full((len(paths), maximum_length, 2), -1, dtype=np.int64)
    lengths = np.empty((len(paths),), dtype=np.int64)
    for index, path in enumerate(paths):
        lengths[index] = len(path)
        packed[index, : len(path)] = np.asarray(path, dtype=np.int64)
    return packed, lengths


def build_constructive_plan(
    *,
    bucket_labels: Sequence[str],
    height: int = 11,
    width: int = 11,
    seed: int = 42,
    backbones_per_pair: int = 4,
    candidate_attempts_per_pair: int = 32,
    config: ConstructiveConfig | None = None,
    progress_callback: PlanProgressCallback | None = None,
    checkpoint_path: Path | None = None,
    resume: bool = False,
) -> ConstructivePlan:
    """Search for up to ``K`` unique backbones for every requested pair.

    A pair that does not reach ``backbones_per_pair`` is retained in the plan
    with an explicit status. This lets a human decide whether to spend more
    search budget or allocate quotas around the verified support.
    """

    if height <= 0 or width <= 0:
        raise ValueError("Grid dimensions must be positive.")
    if backbones_per_pair <= 0:
        raise ValueError("backbones_per_pair must be positive.")
    if candidate_attempts_per_pair <= 0:
        raise ValueError("candidate_attempts_per_pair must be positive.")
    if resume and checkpoint_path is None:
        raise ValueError("resume requires checkpoint_path.")

    config = config or ConstructiveConfig()
    buckets = [parse_bucket_label(label) for label in bucket_labels]
    if len(set(buckets)) != len(buckets):
        raise ValueError("bucket_labels must be unique.")

    layouts: list[np.ndarray] = []
    starts: list[Position] = []
    goals: list[Position] = []
    paths: list[list[Position]] = []
    opposing_values: list[int] = []
    distances: list[int] = []
    pair_records: list[dict[str, object]] = []
    seen_layouts: set[tuple[tuple[int, int], bytes]] = set()
    completed_pair_keys: set[str] = set()

    search_settings = {
        "height": height,
        "width": width,
        "seed": seed,
        "bucket_labels": [bucket.label for bucket in buckets],
        "backbones_per_pair": backbones_per_pair,
        "candidate_attempts_per_pair": candidate_attempts_per_pair,
        "endpoint_attempts": config.endpoint_attempts,
        "path_search_budget": config.path_search_budget,
        "template_attempts": config.template_attempts,
    }

    if resume:
        checkpoint_json = Path(checkpoint_path).with_suffix(".json")
        if not checkpoint_json.exists():
            raise FileNotFoundError(
                f"Checkpoint metadata does not exist: {checkpoint_json}"
            )
        previous = load_constructive_plan(checkpoint_json)
        previous_settings = previous.metadata.get("search_settings")
        if previous_settings != search_settings:
            raise ValueError(
                "Checkpoint search settings do not match this run. "
                f"checkpoint={previous_settings!r}, current={search_settings!r}"
            )
        layouts = [np.array(layout, copy=True) for layout in previous.layouts]
        starts = [tuple(int(value) for value in start) for start in previous.starts]
        goals = [tuple(int(value) for value in goal) for goal in previous.goals]
        paths = [
            [
                tuple(int(value) for value in position)
                for position in previous.paths[index, : previous.path_lengths[index]]
            ]
            for index in range(previous.backbone_count)
        ]
        opposing_values = [int(value) for value in previous.opposing_steps]
        distances = [int(value) for value in previous.manhattan_distances]
        pair_records = [dict(record) for record in previous.pair_records]
        completed_pair_keys = {
            str(record["key"]) for record in pair_records
        }
        seen_layouts = {
            canonical_layout_key(layout) for layout in layouts
        }

    def snapshot_plan(complete: bool) -> ConstructivePlan:
        packed_paths, packed_lengths = _pack_paths(paths)
        layouts_array = (
            np.asarray(layouts, dtype=np.uint8)
            if layouts
            else np.empty((0, height, width), dtype=np.uint8)
        )
        starts_array = (
            np.asarray(starts, dtype=np.int64).reshape((-1, 2))
            if starts
            else np.empty((0, 2), dtype=np.int64)
        )
        goals_array = (
            np.asarray(goals, dtype=np.int64).reshape((-1, 2))
            if goals
            else np.empty((0, 2), dtype=np.int64)
        )
        return ConstructivePlan(
            height=height,
            width=width,
            seed=seed,
            bucket_labels=tuple(bucket.label for bucket in buckets),
            pair_records=tuple(pair_records),
            layouts=layouts_array,
            starts=starts_array,
            goals=goals_array,
            paths=packed_paths,
            path_lengths=packed_lengths,
            opposing_steps=np.asarray(opposing_values, dtype=np.int64),
            manhattan_distances=np.asarray(distances, dtype=np.int64),
            metadata={
                "search_settings": search_settings,
                "checkpoint": {
                    "complete": complete,
                    "completed_pair_count": len(pair_records),
                },
            },
        )

    for bucket_index, bucket in enumerate(buckets):
        candidates = _candidate_pairs(bucket, height, width)
        if progress_callback is not None:
            distances_by_opposing: dict[str, list[int]] = {}
            for opposing, distance in candidates:
                distances_by_opposing.setdefault(str(opposing), []).append(distance)
            progress_callback(
                {
                    "phase": "plan_bucket_start",
                    "bucket": bucket.label,
                    "bucket_index": bucket_index + 1,
                    "bucket_count": len(buckets),
                    "opposing_values": sorted(distances_by_opposing),
                    "distances_by_opposing": distances_by_opposing,
                    "requested_backbones": backbones_per_pair,
                    "candidate_attempts": candidate_attempts_per_pair,
                    "completed_pairs": [
                        record
                        for record in pair_records
                        if record["bucket"] == bucket.label
                    ],
                }
            )
        for pair_index, (opposing, distance) in enumerate(candidates):
            key = pair_key(bucket.label, opposing, distance)
            if key in completed_pair_keys:
                continue
            found_indices: list[int] = []
            duplicate_count = 0
            successful_attempts = 0
            attempts_used = 0
            search_budget_total = (
                candidate_attempts_per_pair
                * config.endpoint_attempts
                * config.template_attempts
                * config.path_search_budget
            )

            per_candidate_budget = (
                config.endpoint_attempts
                * config.template_attempts
                * config.path_search_budget
            )

            def emit_attempt_progress(
                candidate_work_used: int | None = None,
            ) -> None:
                if progress_callback is None:
                    return
                if candidate_work_used is None:
                    candidate_work_used = per_candidate_budget
                search_budget_used = (
                    attempts_used * per_candidate_budget
                    - per_candidate_budget
                    + candidate_work_used
                )
                progress_callback(
                    {
                        "phase": "plan",
                        "bucket": bucket.label,
                        "key": key,
                        "opposing": opposing,
                        "distance": distance,
                        "pair_index": pair_index + 1,
                        "pair_count": len(candidates),
                        "verified_backbones": len(found_indices),
                        "requested_backbones": backbones_per_pair,
                        "attempt": attempts_used,
                        "attempt_count": candidate_attempts_per_pair,
                        "endpoint_attempts": config.endpoint_attempts,
                        "template_attempts": config.template_attempts,
                        "path_search_budget": config.path_search_budget,
                        "search_budget_used": search_budget_used,
                        "search_budget_total": search_budget_total,
                        "search_budget_percent": (
                            100.0 * search_budget_used / search_budget_total
                            if search_budget_total
                            else 100.0
                        ),
                    }
                )

            def emit_search_progress(
                endpoint_index: int,
                template_index: int,
                nodes_used: int,
            ) -> None:
                candidate_work_used = (
                    (endpoint_index * config.template_attempts + template_index)
                    * config.path_search_budget
                    + nodes_used
                )
                emit_attempt_progress(candidate_work_used)

            if progress_callback is not None:
                emit_attempt_progress()

            for attempt in range(candidate_attempts_per_pair):
                if len(found_indices) >= backbones_per_pair:
                    break
                attempts_used = attempt + 1
                candidate_rng = np.random.default_rng(
                    np.random.SeedSequence(
                        [
                            seed,
                            height,
                            width,
                            bucket_index,
                            opposing,
                            distance,
                            attempt,
                        ]
                    )
                )
                template = _construct_backbone(
                    opposing=opposing,
                    distance=distance,
                    height=height,
                    width=width,
                    rng=candidate_rng,
                    config=config,
                    progress_callback=emit_search_progress,
                )
                if template is not None:
                    successful_attempts += 1
                    maze, start, goal, path = template
                    layout_key = canonical_layout_key(maze)
                    if layout_key in seen_layouts:
                        duplicate_count += 1
                    else:
                        seen_layouts.add(layout_key)
                        index = len(layouts)
                        layouts.append(maze)
                        starts.append(start)
                        goals.append(goal)
                        paths.append(path)
                        opposing_values.append(opposing)
                        distances.append(distance)
                        found_indices.append(index)
                emit_attempt_progress()

            if len(found_indices) == backbones_per_pair:
                status = "verified"
            elif found_indices:
                status = "partial"
            else:
                status = "not_found_within_budget"
            pair_records.append(
                {
                    "key": key,
                    "bucket": bucket.label,
                    "opposing_steps": opposing,
                    "manhattan_distance": distance,
                    "backbone_indices": found_indices,
                    "requested_backbones": backbones_per_pair,
                    "candidate_attempts": candidate_attempts_per_pair,
                    "attempts_used": attempts_used,
                    "successful_attempts": successful_attempts,
                    "duplicate_backbones": duplicate_count,
                    "verified_backbones": len(found_indices),
                    "status": status,
                }
            )
            completed_pair_keys.add(key)
            if progress_callback is not None:
                progress_callback(
                    {
                        "phase": "plan_pair_complete",
                        "bucket": bucket.label,
                        "key": key,
                        "opposing": opposing,
                        "distance": distance,
                        "verified_backbones": len(found_indices),
                        "requested_backbones": backbones_per_pair,
                        "attempt": attempts_used,
                        "attempt_count": candidate_attempts_per_pair,
                        "endpoint_attempts": config.endpoint_attempts,
                        "template_attempts": config.template_attempts,
                        "path_search_budget": config.path_search_budget,
                        "search_budget_used": (
                            attempts_used
                            * config.endpoint_attempts
                            * config.template_attempts
                            * config.path_search_budget
                        ),
                        "search_budget_total": search_budget_total,
                        "search_budget_percent": (
                            100.0
                            * attempts_used
                            / candidate_attempts_per_pair
                        ),
                        "duplicate_backbones": duplicate_count,
                        "status": status,
                    }
                )
            if checkpoint_path is not None:
                save_constructive_plan(
                    snapshot_plan(complete=False),
                    checkpoint_path,
                )
        if progress_callback is not None:
            progress_callback(
                {
                    "phase": "plan_bucket_complete",
                    "bucket": bucket.label,
                    "bucket_index": bucket_index + 1,
                    "bucket_count": len(buckets),
                }
            )

    packed_paths, path_lengths = _pack_paths(paths)
    metadata = {
        "schema_version": 1,
        "generation_mode": "constructive_plan",
        "height": height,
        "width": width,
        "seed": seed,
        "bucket_labels": [bucket.label for bucket in buckets],
        "pair_count": len(pair_records),
        "backbone_count": len(layouts),
        "verified_pair_count": sum(
            record["status"] == "verified" for record in pair_records
        ),
        "partial_pair_count": sum(
            record["status"] == "partial" for record in pair_records
        ),
        "not_found_pair_count": sum(
            record["status"] == "not_found_within_budget"
            for record in pair_records
        ),
        "dedupe_scope": "canonical_d4_backbone_layout",
        "pair_records": pair_records,
        "search_settings": search_settings,
        "checkpoint": {
            "complete": True,
            "completed_pair_count": len(pair_records),
        },
    }
    layouts_array = (
        np.asarray(layouts, dtype=np.uint8)
        if layouts
        else np.empty((0, height, width), dtype=np.uint8)
    )
    starts_array = (
        np.asarray(starts, dtype=np.int64).reshape((-1, 2))
        if starts
        else np.empty((0, 2), dtype=np.int64)
    )
    goals_array = (
        np.asarray(goals, dtype=np.int64).reshape((-1, 2))
        if goals
        else np.empty((0, 2), dtype=np.int64)
    )
    final_plan = ConstructivePlan(
        height=height,
        width=width,
        seed=seed,
        bucket_labels=tuple(bucket.label for bucket in buckets),
        pair_records=tuple(pair_records),
        layouts=layouts_array,
        starts=starts_array,
        goals=goals_array,
        paths=packed_paths,
        path_lengths=path_lengths,
        opposing_steps=np.asarray(opposing_values, dtype=np.int64),
        manhattan_distances=np.asarray(distances, dtype=np.int64),
        metadata=metadata,
    )
    if checkpoint_path is not None:
        save_constructive_plan(final_plan, checkpoint_path)
    return final_plan


def save_constructive_plan(plan: ConstructivePlan, output: Path) -> tuple[Path, Path]:
    """Save human-readable JSON metadata and binary backbone arrays."""

    output = Path(output)
    json_path = output.with_suffix(".json")
    npz_path = output.with_suffix(".npz")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    npz_tmp = npz_path.with_name(npz_path.name + ".tmp")
    with npz_tmp.open("wb") as handle:
        np.savez_compressed(
            handle,
            layouts=plan.layouts,
            starts=plan.starts,
            goals=plan.goals,
            paths=plan.paths,
            path_lengths=plan.path_lengths,
            opposing_steps=plan.opposing_steps,
            manhattan_distances=plan.manhattan_distances,
        )
    npz_tmp.replace(npz_path)
    metadata = {
        "schema_version": 1,
        "generation_mode": "constructive_plan",
        "height": plan.height,
        "width": plan.width,
        "seed": plan.seed,
        "bucket_labels": list(plan.bucket_labels),
        "pair_count": plan.pair_count,
        "backbone_count": plan.backbone_count,
        "npz_file": npz_path.name,
        "dedupe_scope": "canonical_d4_backbone_layout",
        "pair_records": list(plan.pair_records),
    }
    metadata.update(plan.metadata)
    metadata["npz_file"] = npz_path.name
    json_tmp = json_path.with_name(json_path.name + ".tmp")
    json_tmp.write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )
    json_tmp.replace(json_path)
    return json_path, npz_path


def load_constructive_plan(metadata_path: Path) -> ConstructivePlan:
    """Load a plan previously written by :func:`save_constructive_plan`."""

    metadata_path = Path(metadata_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    npz_path = metadata_path.parent / metadata["npz_file"]
    with np.load(npz_path, allow_pickle=False) as arrays:
        return ConstructivePlan(
            height=int(metadata["height"]),
            width=int(metadata["width"]),
            seed=int(metadata["seed"]),
            bucket_labels=tuple(metadata["bucket_labels"]),
            pair_records=tuple(metadata["pair_records"]),
            layouts=np.asarray(arrays["layouts"], dtype=np.uint8),
            starts=np.asarray(arrays["starts"], dtype=np.int64),
            goals=np.asarray(arrays["goals"], dtype=np.int64),
            paths=np.asarray(arrays["paths"], dtype=np.int64),
            path_lengths=np.asarray(arrays["path_lengths"], dtype=np.int64),
            opposing_steps=np.asarray(
                arrays["opposing_steps"], dtype=np.int64
            ),
            manhattan_distances=np.asarray(
                arrays["manhattan_distances"], dtype=np.int64
            ),
            metadata=dict(metadata.get("metadata", {}))
            | {
                key: metadata[key]
                for key in ("search_settings", "checkpoint")
                if key in metadata
            },
        )


def default_pair_quotas(
    plan: ConstructivePlan,
    bucket_quotas: Mapping[str, int],
) -> dict[str, int]:
    """Allocate each bucket quota evenly across its verified pairs."""

    allocation: dict[str, int] = {}
    records_by_bucket: dict[str, list[dict[str, object]]] = {}
    for record in plan.pair_records:
        if record["verified_backbones"]:
            records_by_bucket.setdefault(str(record["bucket"]), []).append(record)

    for bucket, quota in bucket_quotas.items():
        if quota < 0:
            raise ValueError("Pair quotas must be non-negative.")
        records = records_by_bucket.get(bucket, [])
        if quota and not records:
            raise ValueError(
                f"No verified constructive pairs are available for bucket {bucket!r}."
            )
        if not records:
            continue
        base, remainder = divmod(int(quota), len(records))
        for index, record in enumerate(sorted(records, key=lambda item: str(item["key"]))):
            allocation[str(record["key"])] = base + (index < remainder)
    return allocation


def _validate_pair_quotas(
    plan: ConstructivePlan,
    bucket_quotas: Mapping[str, int],
    pair_quotas: Mapping[str, int],
) -> dict[str, dict[str, object]]:
    records = {str(record["key"]): record for record in plan.pair_records}
    totals = {bucket: 0 for bucket in bucket_quotas}
    for key, quota in pair_quotas.items():
        if key not in records:
            raise ValueError(f"Pair quota references an unknown pair: {key!r}.")
        if quota < 0:
            raise ValueError(f"Pair quota for {key!r} cannot be negative.")
        record = records[key]
        if not record["verified_backbones"] and quota:
            raise ValueError(f"Pair {key!r} has no verified backbones.")
        bucket = str(record["bucket"])
        if bucket not in totals:
            raise ValueError(
                f"Pair quota {key!r} belongs to unrequested bucket {bucket!r}."
            )
        totals[bucket] += int(quota)
    for bucket, quota in bucket_quotas.items():
        if totals[bucket] != int(quota):
            raise ValueError(
                f"Pair quotas for bucket {bucket!r} sum to {totals[bucket]}, "
                f"expected {quota}."
            )
    return records


def generate_constructive_split_from_plan(
    *,
    plan: ConstructivePlan,
    bucket_quotas: Mapping[str, int],
    pair_quotas: Mapping[str, int] | None = None,
    seed: int = 42,
    max_task_attempts: int = 100_000,
    config: ConstructiveConfig | None = None,
    progress_callback: Callable[[dict[str, object]], None] | None = None,
) -> DifficultySplit:
    """Generate exact tasks from a reviewed backbone plan.

    Pair quotas are explicit when supplied. Otherwise they are allocated
    evenly across verified pairs in each bucket. Backbones within a pair are
    assigned targets as evenly as possible.
    """

    if plan.layouts.ndim != 3 or plan.layouts.shape[1:] != (
        plan.height,
        plan.width,
    ):
        raise ValueError("Plan dimensions do not match its backbone arrays.")
    if max_task_attempts <= 0:
        raise ValueError("max_task_attempts must be positive.")
    config = config or ConstructiveConfig()
    normalized_quotas = {
        parse_bucket_label(label).label: int(quota)
        for label, quota in bucket_quotas.items()
    }
    if sum(normalized_quotas.values()) <= 0:
        raise ValueError("Constructive quotas must contain a positive total.")
    if pair_quotas is None:
        pair_quotas = default_pair_quotas(plan, normalized_quotas)
    records = _validate_pair_quotas(plan, normalized_quotas, pair_quotas)

    targets: list[tuple[str, int]] = []
    for key, quota in sorted(pair_quotas.items()):
        if not quota:
            continue
        backbone_indices = [
            int(index) for index in records[key]["backbone_indices"]
        ]
        base, remainder = divmod(int(quota), len(backbone_indices))
        for index, backbone_index in enumerate(backbone_indices):
            targets.extend(
                [(key, backbone_index)] * (base + (index < remainder))
            )

    rng = np.random.default_rng(seed)
    rng.shuffle(targets)
    seen_layouts: set[tuple[tuple[int, int], bytes]] = set()
    layouts: list[np.ndarray] = []
    seeds: list[int] = []
    layout_indices: list[int] = []
    starts: list[Position] = []
    goals: list[Position] = []
    lengths: list[int] = []
    opposing_values: list[int] = []
    fractions: list[float] = []
    bucket_labels: list[str] = []
    decoration_counts = {"independent_cells": 0, "region_cells": 0}
    attempts = 0

    for target_index, (key, backbone_index) in enumerate(targets):
        while True:
            attempts += 1
            if attempts > max_task_attempts:
                raise RuntimeError(
                    "Could not satisfy reviewed constructive quotas; "
                    f"accepted={len(layouts)}, target_count={len(targets)}, "
                    f"current_pair={key!r}."
                )
            maze = np.array(plan.layouts[backbone_index], copy=True)
            start = tuple(int(value) for value in plan.starts[backbone_index])
            goal = tuple(int(value) for value in plan.goals[backbone_index])
            path_length = int(plan.path_lengths[backbone_index])
            path = [
                tuple(int(value) for value in position)
                for position in plan.paths[backbone_index, :path_length]
            ]
            decoration = decorate_constructed_maze(
                maze,
                path,
                start,
                goal,
                path_length - 1,
                rng,
                config,
            )
            if shortest_path_length(maze, start, goal) != path_length - 1:
                continue
            actual_opposing = opposing_steps(path_length - 1, start, goal)
            expected_opposing = int(plan.opposing_steps[backbone_index])
            if actual_opposing != expected_opposing:
                continue
            layout_key = canonical_layout_key(maze)
            if layout_key in seen_layouts:
                continue
            seen_layouts.add(layout_key)
            layout_index = len(layouts)
            layouts.append(maze)
            layout_seed = int(rng.integers(1_000_000_000))
            seeds.append(layout_seed)
            layout_indices.append(layout_index)
            starts.append(start)
            goals.append(goal)
            lengths.append(path_length - 1)
            opposing_values.append(actual_opposing)
            fractions.append(opposing_fraction(actual_opposing, path_length - 1))
            bucket_labels.append(str(records[key]["bucket"]))
            for name, value in decoration.items():
                decoration_counts[name] += value
            if progress_callback is not None:
                progress_callback(
                    {
                        "phase": "generate",
                        "attempts": attempts,
                        "tasks": len(layouts),
                        "target_tasks": len(targets),
                        "bucket": records[key]["bucket"],
                        "opposing": records[key]["opposing_steps"],
                        "distance": records[key]["manhattan_distance"],
                        "target_index": target_index + 1,
                    }
                )
            break

    lengths_array = np.asarray(lengths, dtype=np.int64)
    opposing_array = np.asarray(opposing_values, dtype=np.int64)
    fractions_array = np.asarray(fractions, dtype=np.float64)
    counts = {
        bucket: int(sum(value == bucket for value in bucket_labels))
        for bucket in normalized_quotas
    }
    metadata = {
        "generation_mode": "constructive_from_plan",
        "difficulty_metric": "(optimal_path_length - manhattan_distance) / 2",
        "difficulty_bucket_quotas": normalized_quotas,
        "difficulty_bucket_counts": counts,
        "difficulty_mean_opposing_steps": float(np.mean(opposing_array)),
        "difficulty_mean_opposing_fraction": float(np.mean(fractions_array)),
        "difficulty_weighted_opposing_fraction": float(
            opposing_array.sum() / lengths_array.sum()
        ),
        "generation_attempts": attempts,
        "layout_count": len(layouts),
        "task_count": len(lengths),
        "tasks_per_layout_max": 1,
        "dedupe_scope": "canonical_d4_layout",
        "unique_layouts": len(seen_layouts),
        "pair_quotas": dict(pair_quotas),
        "plan_backbone_count": plan.backbone_count,
        "decoration_mode": config.decoration_mode,
        "decoration_open_probability": config.decoration_open_probability,
        "region_growth_probability": config.region_growth_probability,
        "decoration_cells": decoration_counts,
    }
    return DifficultySplit(
        layouts=np.asarray(layouts, dtype=np.uint8),
        seeds=np.asarray(seeds, dtype=np.int64),
        layout_indices=np.asarray(layout_indices, dtype=np.int64),
        starts=np.asarray(starts, dtype=np.int64),
        goals=np.asarray(goals, dtype=np.int64),
        optimal_path_lengths=lengths_array,
        opposing_steps=opposing_array,
        opposing_fractions=fractions_array,
        bucket_labels=np.asarray(bucket_labels),
        metadata=metadata,
    )

