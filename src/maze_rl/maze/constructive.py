"""Constructive difficulty-controlled maze generation."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Callable, Mapping

import numpy as np

from maze_rl.maze.augmentation import canonical_layout_key
from maze_rl.maze.difficulty import (
    DifficultyBucket,
    DifficultySplit,
    opposing_fraction,
    opposing_steps,
    parse_bucket_label,
)
from maze_rl.maze.pathfinding import shortest_path_length
from maze_rl.maze.optimization_bounds import certified_induced_path_bounds


Position = tuple[int, int]
_DIRECTIONS = ((-1, 0), (1, 0), (0, -1), (0, 1))
_DECORATION_MODES = {"none", "independent", "regions", "both"}


@dataclass(frozen=True)
class ConstructiveConfig:
    """Controls for path construction and non-backbone decoration."""

    decoration_mode: str = "both"
    decoration_recipe_weights: tuple[tuple[str, float], ...] | None = None
    decoration_open_probability: float = 0.25
    decoration_open_probability_min: float | None = None
    decoration_open_probability_max: float | None = None
    region_growth_probability: float = 0.35
    region_growth_probability_min: float | None = None
    region_growth_probability_max: float | None = None
    region_attempts: int = 24
    region_attempts_min: int | None = None
    region_attempts_max: int | None = None
    max_region_size: int = 12
    max_region_size_min: int | None = None
    max_region_size_max: int | None = None
    endpoint_attempts: int = 128
    path_search_budget: int = 50_000
    template_attempts: int = 8


def parse_decoration_recipe_weights(
    spec: str,
) -> tuple[tuple[str, float], ...]:
    """Parse ``none=0.1,independent=0.3,regions=0.2,both=0.4``."""

    entries: list[tuple[str, float]] = []
    for item in spec.split(","):
        if "=" not in item:
            raise ValueError(
                f"Invalid decoration recipe weight {item!r}; use mode=weight."
            )
        mode, raw_weight = item.split("=", 1)
        mode = mode.strip()
        try:
            weight = float(raw_weight.strip())
        except ValueError as error:
            raise ValueError(f"Invalid decoration recipe weight: {item!r}") from error
        entries.append((mode, weight))
    if not entries:
        raise ValueError("Decoration recipe weights cannot be empty.")
    return tuple(entries)


def _neighbors(position: Position, height: int, width: int):
    row, col = position
    for delta_row, delta_col in _DIRECTIONS:
        next_position = (row + delta_row, col + delta_col)
        if (
            0 <= next_position[0] < height
            and 0 <= next_position[1] < width
        ):
            yield next_position


def _candidate_opposing_values(
    bucket: DifficultyBucket,
    height: int,
    width: int,
) -> list[int]:
    maximum = (height * width - 2) // 2
    certified_bounds = certified_induced_path_bounds(height, width)
    if certified_bounds is not None:
        maximum = min(maximum, certified_bounds.maximum_opposing_steps)
    upper = maximum if bucket.maximum is None else min(bucket.maximum, maximum)
    if upper < bucket.minimum:
        return []
    return list(range(bucket.minimum, upper + 1))


def _candidate_manhattan_values(
    opposing: int,
    height: int,
    width: int,
) -> list[int]:
    maximum_distance = height + width - 2
    maximum_length = height * width - 1
    certified_bounds = certified_induced_path_bounds(height, width)
    maximum_objective = None
    if certified_bounds is not None:
        maximum_objective = certified_bounds.maximum_joint_objective
    return [
        distance
        for distance in range(1, maximum_distance + 1)
        if distance + 2 * opposing <= maximum_length
        and (
            maximum_objective is None
            or distance + 4 * opposing + 2 <= maximum_objective
        )
    ]


@lru_cache(maxsize=None)
def _endpoint_pairs_for_distance(
    distance: int,
    height: int,
    width: int,
) -> tuple[tuple[Position, Position], ...]:
    pairs: list[tuple[Position, Position]] = []
    for start_row in range(height):
        for start_col in range(width):
            start = (start_row, start_col)
            for goal_row in range(height):
                for goal_col in range(width):
                    goal = (goal_row, goal_col)
                    if start != goal and abs(start_row - goal_row) + abs(start_col - goal_col) == distance:
                        pairs.append((start, goal))
    return tuple(pairs)


def _endpoint_pairs(
    distance: int,
    height: int,
    width: int,
    rng: np.random.Generator,
) -> list[tuple[Position, Position]]:
    pairs = list(_endpoint_pairs_for_distance(distance, height, width))
    rng.shuffle(pairs)
    return pairs


def _induced_path_search(
    start: Position,
    goal: Position,
    length: int,
    height: int,
    width: int,
    rng: np.random.Generator,
    budget: int,
    progress_callback: Callable[[int], None] | None = None,
) -> list[Position] | None:
    """Find a self-avoiding path without nonconsecutive grid chords."""
    path = [start]
    visited = {start}
    attempts = 0
    progress_interval = max(1, budget // 10)
    last_reported_attempts = 0

    def search(current: Position) -> list[Position] | None:
        nonlocal attempts, last_reported_attempts
        attempts += 1
        if progress_callback is not None and (
            attempts == 1
            or attempts - last_reported_attempts >= progress_interval
            or attempts >= budget
        ):
            progress_callback(min(attempts, budget))
            last_reported_attempts = attempts
        if attempts > budget:
            return None

        steps_used = len(path) - 1
        remaining = length - steps_used
        manhattan = abs(current[0] - goal[0]) + abs(current[1] - goal[1])
        if manhattan > remaining or (remaining - manhattan) % 2:
            return None
        if remaining == 0:
            return list(path) if current == goal else None
        if current == goal:
            return None

        choices = list(_neighbors(current, height, width))
        rng.shuffle(choices)
        choices.sort(
            key=lambda position: abs(position[0] - goal[0]) + abs(position[1] - goal[1])
        )
        for next_position in choices:
            if next_position in visited:
                continue
            if next_position == goal and remaining != 1:
                continue
            if any(
                abs(previous[0] - next_position[0])
                + abs(previous[1] - next_position[1])
                == 1
                for previous in path[:-1]
            ):
                continue
            visited.add(next_position)
            path.append(next_position)
            result = search(next_position)
            if result is not None:
                return result
            path.pop()
            visited.remove(next_position)
        return None

    result = search(start)
    if progress_callback is not None:
        progress_callback(min(attempts, budget))
    return result


def _construct_backbone(
    *,
    opposing: int,
    distance: int,
    height: int,
    width: int,
    rng: np.random.Generator,
    config: ConstructiveConfig,
    progress_callback: Callable[[int, int, int], None] | None = None,
) -> tuple[np.ndarray, Position, Position, list[Position]] | None:
    length = distance + 2 * opposing
    pairs = _endpoint_pairs(distance, height, width, rng)
    for endpoint_index, (start, goal) in enumerate(
        pairs[: config.endpoint_attempts]
    ):
        for template_index in range(config.template_attempts):
            search_progress_callback = None
            if progress_callback is not None:
                search_progress_callback = (
                    lambda nodes, endpoint_index=endpoint_index, template_index=template_index: progress_callback(
                        endpoint_index,
                        template_index,
                        nodes,
                    )
                )
            path = _induced_path_search(
                start,
                goal,
                length,
                height,
                width,
                rng,
                config.path_search_budget,
                progress_callback=search_progress_callback,
            )
            if path is None:
                continue
            maze = np.ones((height, width), dtype=np.uint8)
            for row, col in path:
                maze[row, col] = 0
            if shortest_path_length(maze, start, goal) == length:
                return maze, start, goal, path
    return None


def _build_template_catalog(
    bucket: DifficultyBucket,
    *,
    height: int,
    width: int,
    seed: int,
    config: ConstructiveConfig,
    progress_callback: Callable[[dict[str, object]], None] | None = None,
    bucket_index: int = 0,
    bucket_count: int = 1,
) -> dict[int, dict[int, tuple[np.ndarray, Position, Position, list[Position]]]]:
    """Find one verified backbone template for each feasible ``(O, D)``."""
    catalog: dict[
        int,
        dict[int, tuple[np.ndarray, Position, Position, list[Position]]],
    ] = {}
    opposing_values = _candidate_opposing_values(bucket, height, width)
    for opposing_index, opposing in enumerate(opposing_values, start=1):
        templates_by_distance = {}
        distance_values = _candidate_manhattan_values(
            opposing,
            height,
            width,
        )
        for distance_index, distance in enumerate(distance_values, start=1):
            if progress_callback is not None:
                progress_callback(
                    {
                        "phase": "catalog",
                        "bucket": bucket.label,
                        "bucket_index": bucket_index + 1,
                        "bucket_count": bucket_count,
                        "opposing": opposing,
                        "opposing_index": opposing_index,
                        "opposing_count": len(opposing_values),
                        "distance": distance,
                        "distance_index": distance_index,
                        "distance_count": len(distance_values),
                    }
                )
            template_rng = np.random.default_rng(
                np.random.SeedSequence(
                    [seed, bucket.minimum, opposing, distance]
                )
            )
            template = _construct_backbone(
                opposing=opposing,
                distance=distance,
                height=height,
                width=width,
                rng=template_rng,
                config=config,
            )
            if template is not None:
                templates_by_distance[distance] = template
        if templates_by_distance:
            catalog[opposing] = templates_by_distance
    return catalog


def _preserves_target(
    maze: np.ndarray,
    start: Position,
    goal: Position,
    target_length: int,
) -> bool:
    return shortest_path_length(maze, start, goal) == target_length


def _sample_float_range(
    rng: np.random.Generator,
    value: float,
    minimum: float | None,
    maximum: float | None,
) -> float:
    lower = value if minimum is None else minimum
    upper = value if maximum is None else maximum
    if not 0 <= lower <= upper <= 1:
        raise ValueError("Decoration probability ranges must be within [0, 1].")
    return float(lower if lower == upper else rng.uniform(lower, upper))


def _sample_int_range(
    rng: np.random.Generator,
    value: int,
    minimum: int | None,
    maximum: int | None,
) -> int:
    lower = value if minimum is None else minimum
    upper = value if maximum is None else maximum
    if lower <= 0 or upper < lower:
        raise ValueError("Decoration integer ranges must be positive and ordered.")
    return int(lower if lower == upper else rng.integers(lower, upper + 1))


def _choose_decoration_mode(
    rng: np.random.Generator,
    config: ConstructiveConfig,
) -> str:
    if config.decoration_recipe_weights is None:
        mode = config.decoration_mode
        if mode not in _DECORATION_MODES:
            raise ValueError(f"Unknown decoration mode: {mode}")
        return mode
    modes = [mode for mode, _ in config.decoration_recipe_weights]
    weights = np.asarray(
        [weight for _, weight in config.decoration_recipe_weights],
        dtype=np.float64,
    )
    if not modes or any(mode not in _DECORATION_MODES for mode in modes):
        raise ValueError("Decoration recipe weights contain an unknown mode.")
    if any(weight < 0 for weight in weights) or not weights.sum():
        raise ValueError("Decoration recipe weights must have positive mass.")
    weights /= weights.sum()
    return str(rng.choice(modes, p=weights))


def _decorate_independent(
    maze: np.ndarray,
    path_cells: set[Position],
    start: Position,
    goal: Position,
    target_length: int,
    rng: np.random.Generator,
    probability: float,
) -> int:
    height, width = maze.shape
    cells = [
        (row, col)
        for row in range(height)
        for col in range(width)
        if (row, col) not in path_cells
    ]
    rng.shuffle(cells)
    accepted = 0
    for row, col in cells:
        if rng.random() >= probability:
            continue
        maze[row, col] = 0
        if _preserves_target(maze, start, goal, target_length):
            accepted += 1
        else:
            maze[row, col] = 1
    return accepted


def _region_proposal(
    maze: np.ndarray,
    path_cells: set[Position],
    rng: np.random.Generator,
    growth_probability: float,
    max_region_size: int,
) -> set[Position]:
    height, width = maze.shape
    candidates = [
        (row, col)
        for row in range(height)
        for col in range(width)
        if maze[row, col] == 1 and (row, col) not in path_cells
    ]
    if not candidates:
        return set()
    seed = candidates[int(rng.integers(len(candidates)))]
    region = {seed}
    frontier = [seed]
    while frontier and len(region) < max_region_size:
        current = frontier.pop(int(rng.integers(len(frontier))))
        neighbors = list(_neighbors(current, height, width))
        rng.shuffle(neighbors)
        for neighbor in neighbors:
            if len(region) >= max_region_size:
                break
            if neighbor in region or neighbor in path_cells or maze[neighbor] == 0:
                continue
            if rng.random() < growth_probability:
                region.add(neighbor)
                frontier.append(neighbor)
    return region


def _decorate_regions(
    maze: np.ndarray,
    path_cells: set[Position],
    start: Position,
    goal: Position,
    target_length: int,
    rng: np.random.Generator,
    config: ConstructiveConfig,
) -> int:
    accepted = 0
    attempts = _sample_int_range(
        rng,
        config.region_attempts,
        config.region_attempts_min,
        config.region_attempts_max,
    )
    for _ in range(attempts):
        growth_probability = _sample_float_range(
            rng,
            config.region_growth_probability,
            config.region_growth_probability_min,
            config.region_growth_probability_max,
        )
        max_region_size = _sample_int_range(
            rng,
            config.max_region_size,
            config.max_region_size_min,
            config.max_region_size_max,
        )
        region = _region_proposal(
            maze,
            path_cells,
            rng,
            growth_probability,
            max_region_size,
        )
        if not region:
            continue
        for row, col in region:
            maze[row, col] = 0
        if _preserves_target(maze, start, goal, target_length):
            accepted += len(region)
        else:
            for row, col in region:
                maze[row, col] = 1
    return accepted


def decorate_constructed_maze(
    maze: np.ndarray,
    path: list[Position],
    start: Position,
    goal: Position,
    target_length: int,
    rng: np.random.Generator,
    config: ConstructiveConfig,
) -> dict[str, int]:
    """Add random non-backbone cells while preserving the target distance."""
    mode = _choose_decoration_mode(rng, config)
    path_cells = set(path)
    independent = 0
    regions = 0
    if mode in {"independent", "both"}:
        probability = _sample_float_range(
            rng,
            config.decoration_open_probability,
            config.decoration_open_probability_min,
            config.decoration_open_probability_max,
        )
        independent = _decorate_independent(
            maze,
            path_cells,
            start,
            goal,
            target_length,
            rng,
            probability,
        )
    if mode in {"regions", "both"}:
        regions = _decorate_regions(
            maze,
            path_cells,
            start,
            goal,
            target_length,
            rng,
            config,
        )
    return {
        "independent_cells": independent,
        "region_cells": regions,
    }


def generate_constructive_split(
    *,
    bucket_quotas: Mapping[str, int],
    height: int = 11,
    width: int = 11,
    seed: int = 42,
    max_task_attempts: int = 100_000,
    config: ConstructiveConfig | None = None,
    progress_callback: Callable[[dict[str, object]], None] | None = None,
) -> DifficultySplit:
    """Construct exact tasks and decorate them without shortening paths.

    Constructive mode emits one task per layout. This keeps each generated
    layout tied to one sampled ``(O, D)`` target and makes global dedupe
    unambiguous. Multi-task packing can be added after the template catalog is
    established.
    """
    config = config or ConstructiveConfig()
    buckets = {
        parse_bucket_label(label): int(quota)
        for label, quota in bucket_quotas.items()
    }
    if any(quota < 0 for quota in buckets.values()) or not sum(buckets.values()):
        raise ValueError("Constructive quotas must contain a positive total.")
    for probability in (
        config.decoration_open_probability,
        config.region_growth_probability,
    ):
        if not 0 <= probability <= 1:
            raise ValueError("Decoration probabilities must be in [0, 1].")

    remaining = {bucket.label: quota for bucket, quota in buckets.items()}
    rng = np.random.default_rng(seed)
    layouts: list[np.ndarray] = []
    seeds: list[int] = []
    layout_indices: list[int] = []
    starts: list[Position] = []
    goals: list[Position] = []
    lengths: list[int] = []
    opposing_values: list[int] = []
    fractions: list[float] = []
    bucket_labels: list[str] = []
    seen_layouts: set[tuple[tuple[int, int], bytes]] = set()
    decoration_counts = {"independent_cells": 0, "region_cells": 0}
    attempts = 0
    template_catalog = {
        bucket.label: _build_template_catalog(
            bucket,
            height=height,
            width=width,
            seed=seed + index,
            config=config,
            progress_callback=progress_callback,
            bucket_index=index,
            bucket_count=len(buckets),
        )
        for index, bucket in enumerate(buckets)
    }
    unavailable_buckets = [
        label for label, catalog in template_catalog.items() if not catalog
    ]
    if unavailable_buckets:
        raise RuntimeError(
            "No constructive backbone templates were found for: "
            + ", ".join(unavailable_buckets)
        )

    while any(value > 0 for value in remaining.values()):
        attempts += 1
        if attempts > max_task_attempts:
            raise RuntimeError(
                "Could not satisfy constructive difficulty quotas; "
                f"remaining={remaining}."
            )
        eligible_buckets = [
            bucket for bucket in buckets if remaining[bucket.label] > 0
        ]
        bucket = eligible_buckets[int(rng.integers(len(eligible_buckets)))]
        bucket_catalog = template_catalog[bucket.label]
        opposing = int(rng.choice(sorted(bucket_catalog)))
        distance_catalog = bucket_catalog[opposing]
        selected_distance = int(rng.choice(sorted(distance_catalog)))
        template = distance_catalog[selected_distance]
        constructed = (
            np.array(template[0], copy=True),
            template[1],
            template[2],
            list(template[3]),
        )

        maze, start, goal, path = constructed
        target_length = selected_distance + 2 * opposing
        decoration = decorate_constructed_maze(
            maze,
            path,
            start,
            goal,
            target_length,
            rng,
            config,
        )
        if shortest_path_length(maze, start, goal) != target_length:
            continue
        actual_opposing = opposing_steps(target_length, start, goal)
        if actual_opposing != opposing:
            continue
        layout_key = canonical_layout_key(maze)
        if layout_key in seen_layouts:
            continue
        seen_layouts.add(layout_key)

        layout_index = len(layouts)
        layout_seed = int(rng.integers(1_000_000_000))
        layouts.append(maze)
        seeds.append(layout_seed)
        layout_indices.append(layout_index)
        starts.append(start)
        goals.append(goal)
        lengths.append(target_length)
        opposing_values.append(actual_opposing)
        fractions.append(opposing_fraction(actual_opposing, target_length))
        bucket_labels.append(bucket.label)
        remaining[bucket.label] -= 1
        for key, value in decoration.items():
            decoration_counts[key] += value
        if progress_callback is not None:
            progress_callback(
                {
                    "attempts": attempts,
                    "layouts": len(layouts),
                    "tasks": len(lengths),
                    "remaining": dict(remaining),
                }
            )

    lengths_array = np.asarray(lengths, dtype=np.int64)
    opposing_array = np.asarray(opposing_values, dtype=np.int64)
    fractions_array = np.asarray(fractions, dtype=np.float64)
    counts = {
        label: int(sum(value == label for value in bucket_labels))
        for label in remaining
    }
    metadata = {
        "generation_mode": "constructive",
        "difficulty_metric": "(optimal_path_length - manhattan_distance) / 2",
        "difficulty_bucket_quotas": {
            bucket.label: quota for bucket, quota in buckets.items()
        },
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
        "feasible_opposing_values": {
            label: sorted(catalog)
            for label, catalog in template_catalog.items()
        },
        "feasible_manhattan_values_by_opposing": {
            label: {
                str(opposing): sorted(distance_catalog)
                for opposing, distance_catalog in catalog.items()
            }
            for label, catalog in template_catalog.items()
        },
        "decoration_mode": config.decoration_mode,
        "decoration_open_probability": config.decoration_open_probability,
        "region_growth_probability": config.region_growth_probability,
        "decoration_cells": decoration_counts,
    }
    certified_bounds = certified_induced_path_bounds(height, width)
    if certified_bounds is not None:
        metadata["certified_induced_path_bounds"] = {
            "maximum_joint_objective": certified_bounds.maximum_joint_objective,
            "maximum_opposing_steps": certified_bounds.maximum_opposing_steps,
            "path_length_at_joint_optimum": (
                certified_bounds.path_length_at_joint_optimum
            ),
            "source": certified_bounds.source,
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
