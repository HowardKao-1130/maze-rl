"""Difficulty metrics and quota-based maze-task generation."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Callable, Mapping

import numpy as np

from maze_rl.maze.generator import generate_valid_maze
from maze_rl.maze.pathfinding import (
    Position,
    shortest_distances,
    traversable_positions,
)


_EXACT_BUCKET = re.compile(r"^(\d+)$")
_RANGE_BUCKET = re.compile(r"^(\d+)\s*-\s*(\d+)$")
_LOWER_BUCKET = re.compile(r"^(\d+)\s*\+$")


@dataclass(frozen=True)
class DifficultyBucket:
    """An inclusive integer difficulty interval."""

    label: str
    minimum: int
    maximum: int | None = None

    def contains(self, value: int) -> bool:
        return value >= self.minimum and (
            self.maximum is None or value <= self.maximum
        )


@dataclass(frozen=True)
class DifficultySplit:
    """Generated layouts, tasks, and per-task difficulty measurements."""

    layouts: np.ndarray
    seeds: np.ndarray
    layout_indices: np.ndarray
    starts: np.ndarray
    goals: np.ndarray
    optimal_path_lengths: np.ndarray
    opposing_steps: np.ndarray
    opposing_fractions: np.ndarray
    bucket_labels: np.ndarray
    metadata: dict[str, object]


def parse_bucket_label(label: str) -> DifficultyBucket:
    """Parse ``0``, ``1-2``, or ``11+`` into a difficulty bucket."""
    normalized = label.strip()
    exact = _EXACT_BUCKET.fullmatch(normalized)
    if exact:
        value = int(exact.group(1))
        return DifficultyBucket(str(value), value, value)

    interval = _RANGE_BUCKET.fullmatch(normalized)
    if interval:
        minimum = int(interval.group(1))
        maximum = int(interval.group(2))
        if maximum < minimum:
            raise ValueError(f"Invalid difficulty bucket: {label!r}")
        return DifficultyBucket(f"{minimum}-{maximum}", minimum, maximum)

    lower = _LOWER_BUCKET.fullmatch(normalized)
    if lower:
        minimum = int(lower.group(1))
        return DifficultyBucket(f"{minimum}+", minimum, None)

    raise ValueError(
        f"Invalid difficulty bucket {label!r}; use N, N-M, or N+."
    )


def parse_bucket_quotas(spec: str) -> dict[str, int]:
    """Parse ``0=100,1-2=200,3+=300`` into ordered bucket quotas."""
    if not spec.strip():
        raise ValueError("Difficulty bucket quotas cannot be empty.")

    parsed: dict[DifficultyBucket, int] = {}
    for item in spec.split(","):
        if "=" not in item:
            raise ValueError(
                f"Invalid quota {item!r}; use bucket=count."
            )
        label, raw_quota = item.split("=", 1)
        bucket = parse_bucket_label(label)
        try:
            quota = int(raw_quota.strip())
        except ValueError as error:
            raise ValueError(f"Invalid quota count: {raw_quota!r}") from error
        if quota < 0:
            raise ValueError("Difficulty bucket quotas must be non-negative.")
        if bucket in parsed:
            raise ValueError(f"Duplicate difficulty bucket: {bucket.label}")
        parsed[bucket] = quota

    buckets = sorted(parsed, key=lambda bucket: (bucket.minimum, bucket.maximum is None, bucket.maximum or -1))
    for previous, current in zip(buckets, buckets[1:]):
        previous_end = previous.maximum
        if previous_end is None or previous_end >= current.minimum:
            raise ValueError(
                "Difficulty buckets must not overlap: "
                f"{previous.label!r} and {current.label!r}."
            )

    quotas = {bucket.label: parsed[bucket] for bucket in buckets}
    if sum(quotas.values()) <= 0:
        raise ValueError("At least one difficulty quota must be positive.")
    return quotas


def opposing_steps(
    optimal_path_length: int,
    start: Position,
    goal: Position,
) -> int:
    """Return obstacle-induced steps away from the goal on an optimal path.

    Every grid step changes Manhattan distance by one. If an optimal path has
    length ``L`` and the start-goal Manhattan distance is ``D``, then the
    number of away steps is ``(L - D) / 2``. This is invariant across all
    optimal paths for the same task.
    """
    manhattan_distance = abs(start[0] - goal[0]) + abs(start[1] - goal[1])
    difference = int(optimal_path_length) - manhattan_distance
    if difference < 0 or difference % 2:
        raise ValueError(
            "Optimal path length is incompatible with the Manhattan distance."
        )
    return difference // 2


def opposing_fraction(opposing: int, optimal_path_length: int) -> float:
    """Return opposing steps as a fraction of the optimal path length."""
    if optimal_path_length <= 0:
        raise ValueError("Optimal path length must be positive.")
    return float(opposing) / float(optimal_path_length)


def _buckets_from_quotas(
    bucket_quotas: Mapping[str, int],
) -> tuple[DifficultyBucket, dict[str, int]]:
    parsed = {
        parse_bucket_label(label): int(quota)
        for label, quota in bucket_quotas.items()
    }
    if not parsed:
        raise ValueError("At least one difficulty bucket is required.")
    normalized = {bucket.label: parsed[bucket] for bucket in parsed}
    reparsed = parse_bucket_quotas(
        ",".join(f"{label}={quota}" for label, quota in normalized.items())
    )
    buckets = tuple(parse_bucket_label(label) for label in reparsed)
    return buckets, reparsed


def _bucket_for(
    value: int,
    buckets: tuple[DifficultyBucket, ...],
) -> str | None:
    for bucket in buckets:
        if bucket.contains(value):
            return bucket.label
    return None


def _candidate_tasks(
    maze: np.ndarray,
    buckets: tuple[DifficultyBucket, ...],
    min_path_length: int,
) -> dict[str, list[tuple[Position, Position, int, int]]]:
    candidates = {bucket.label: [] for bucket in buckets}
    for start in traversable_positions(maze):
        distances = shortest_distances(maze, start)
        for goal, distance in distances.items():
            if goal == start or distance < min_path_length:
                continue
            opposing = opposing_steps(distance, start, goal)
            bucket = _bucket_for(opposing, buckets)
            if bucket is not None:
                candidates[bucket].append(
                    (start, goal, int(distance), opposing)
                )
    return candidates


def generate_difficulty_split(
    *,
    bucket_quotas: Mapping[str, int],
    height: int = 11,
    width: int = 11,
    wall_probability: float = 0.25,
    min_path_length: int = 3,
    tasks_per_layout: int = 5,
    seed: int = 42,
    max_layout_attempts: int = 100_000,
    progress_callback: Callable[[dict[str, object]], None] | None = None,
) -> DifficultySplit:
    """Generate tasks until every arbitrary difficulty quota is exact.

    A generated layout contributes at most ``tasks_per_layout`` tasks, but
    the quotas are global to this split. The final accepted layout may
    contribute fewer tasks when the quotas do not divide evenly.
    """
    if height <= 0 or width <= 0:
        raise ValueError("Maze dimensions must be positive.")
    if not 0 <= wall_probability < 1:
        raise ValueError("wall_probability must be in [0, 1).")
    if min_path_length < 0:
        raise ValueError("min_path_length must be non-negative.")
    if tasks_per_layout <= 0:
        raise ValueError("tasks_per_layout must be positive.")
    if max_layout_attempts <= 0:
        raise ValueError("max_layout_attempts must be positive.")

    buckets, quotas = _buckets_from_quotas(bucket_quotas)
    remaining = dict(quotas)
    rng = np.random.default_rng(seed)
    layouts: list[np.ndarray] = []
    layout_seeds: list[int] = []
    layout_indices: list[int] = []
    starts: list[Position] = []
    goals: list[Position] = []
    lengths: list[int] = []
    opposing: list[int] = []
    bucket_labels: list[str] = []
    attempts = 0

    while any(value > 0 for value in remaining.values()):
        attempts += 1
        if attempts > max_layout_attempts:
            missing = {
                label: count
                for label, count in remaining.items()
                if count > 0
            }
            raise RuntimeError(
                "Could not satisfy difficulty quotas within "
                f"{max_layout_attempts} layout attempts; missing {missing}."
            )

        layout_seed = int(rng.integers(1_000_000_000))
        layout_rng = np.random.default_rng(layout_seed)
        maze, _, _ = generate_valid_maze(
            height=height,
            width=width,
            wall_probability=wall_probability,
            rng=layout_rng,
            min_path_length=min_path_length,
        )
        candidates = _candidate_tasks(maze, buckets, min_path_length)
        slots = min(tasks_per_layout, sum(remaining.values()))
        selected: list[tuple[Position, Position, int, int, str]] = []

        for bucket in buckets:
            if slots <= 0:
                break
            label = bucket.label
            available = candidates[label]
            take = min(remaining[label], len(available), slots)
            if take <= 0:
                continue
            selected_indices = rng.choice(len(available), size=take, replace=False)
            for index in np.atleast_1d(selected_indices):
                start, goal, length, away = available[int(index)]
                selected.append((start, goal, length, away, label))
            slots -= take

        if not selected:
            continue

        layout_index = len(layouts)
        layouts.append(maze)
        layout_seeds.append(layout_seed)
        for start, goal, length, away, label in selected:
            layout_indices.append(layout_index)
            starts.append(start)
            goals.append(goal)
            lengths.append(length)
            opposing.append(away)
            bucket_labels.append(label)
            remaining[label] -= 1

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
    opposing_array = np.asarray(opposing, dtype=np.int64)
    fractions_array = np.asarray(
        [opposing_fraction(away, length) for away, length in zip(opposing, lengths)],
        dtype=np.float64,
    )
    counts = {
        label: int(sum(bucket == label for bucket in bucket_labels))
        for label in quotas
    }
    metadata = {
        "difficulty_metric": "(optimal_path_length - manhattan_distance) / 2",
        "difficulty_bucket_quotas": quotas,
        "difficulty_bucket_counts": counts,
        "difficulty_mean_opposing_steps": float(np.mean(opposing_array)),
        "difficulty_mean_opposing_fraction": float(np.mean(fractions_array)),
        "difficulty_weighted_opposing_fraction": float(
            opposing_array.sum() / lengths_array.sum()
        ),
        "difficulty_min_opposing_steps": int(opposing_array.min()),
        "difficulty_max_opposing_steps": int(opposing_array.max()),
        "generation_attempts": attempts,
        "layout_count": len(layouts),
        "task_count": len(lengths),
        "tasks_per_layout_max": tasks_per_layout,
    }
    return DifficultySplit(
        layouts=np.asarray(layouts, dtype=np.uint8),
        seeds=np.asarray(layout_seeds, dtype=np.int64),
        layout_indices=np.asarray(layout_indices, dtype=np.int64),
        starts=np.asarray(starts, dtype=np.int64),
        goals=np.asarray(goals, dtype=np.int64),
        optimal_path_lengths=lengths_array,
        opposing_steps=opposing_array,
        opposing_fractions=fractions_array,
        bucket_labels=np.asarray(bucket_labels),
        metadata=metadata,
    )
