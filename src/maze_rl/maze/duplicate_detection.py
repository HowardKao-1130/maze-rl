"""Detection helpers for exact and near-duplicate maze layouts."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

from maze_rl.maze.augmentation import canonical_layout_key


TRANSFORM_NAMES = (
    "rotate_0",
    "rotate_0_reflect",
    "rotate_90",
    "rotate_90_reflect",
    "rotate_180",
    "rotate_180_reflect",
    "rotate_270",
    "rotate_270_reflect",
)
Position = tuple[int, int]


@dataclass(frozen=True)
class LayoutRecord:
    """One layout and the dataset location from which it was loaded."""

    source: str
    layout_index: int
    layout: np.ndarray
    seed: int | None = None
    record_id: str | None = None
    start: tuple[int, int] | None = None
    goal: tuple[int, int] | None = None

    def reference(self) -> dict[str, object]:
        """Return a JSON-compatible reference for this layout."""
        result: dict[str, object] = {
            "source": self.source,
            "layout_index": self.layout_index,
        }
        if self.seed is not None:
            result["seed"] = self.seed
        if self.record_id is not None:
            result["run_id"] = self.record_id
        if self.start is not None:
            result["start"] = list(self.start)
        if self.goal is not None:
            result["goal"] = list(self.goal)
        return result


@dataclass(frozen=True)
class LayoutMatch:
    """A pair of layouts related by an exact, D4, or near match."""

    first: int
    second: int
    kind: str
    cell_differences: int
    similarity: float
    transform: str
    task_relation: str | None = None

    def as_dict(self, records: Sequence[LayoutRecord]) -> dict[str, object]:
        return {
            "kind": self.kind,
            "first": records[self.first].reference(),
            "second": records[self.second].reference(),
            "cell_differences": self.cell_differences,
            "similarity": self.similarity,
            "transform": self.transform,
            **(
                {}
                if self.task_relation is None
                else {"task_relation": self.task_relation}
            ),
        }


def spatial_transforms(
    layout: np.ndarray,
) -> Iterable[tuple[str, np.ndarray]]:
    """Yield the eight D4 transforms of a layout."""
    array = np.asarray(layout, dtype=np.uint8)
    for quarter_turns in range(4):
        rotated = np.rot90(array, quarter_turns)
        yield TRANSFORM_NAMES[quarter_turns * 2], rotated
        yield (
            TRANSFORM_NAMES[quarter_turns * 2 + 1],
            np.fliplr(rotated),
        )


def minimum_d4_hamming_distance(
    first: np.ndarray,
    second: np.ndarray,
) -> tuple[int, str] | None:
    """Return the minimum cell difference after transforming ``first``.

    ``None`` is returned when the layouts cannot have the same shape under a
    D4 transform, which is possible for rectangular layouts.
    """
    first_array = np.asarray(first, dtype=np.uint8)
    second_array = np.asarray(second, dtype=np.uint8)
    best: tuple[int, str] | None = None
    for name, transformed in spatial_transforms(first_array):
        if transformed.shape != second_array.shape:
            continue
        distance = int(np.count_nonzero(transformed != second_array))
        if best is None or distance < best[0]:
            best = distance, name
    return best


def transform_position(
    position: Position,
    shape: tuple[int, int],
    transform: str,
) -> Position:
    """Apply one named D4 transform to a row/column position."""
    quarter_turns = TRANSFORM_NAMES.index(transform) // 2
    reflected = transform.endswith("_reflect")
    height, width = shape
    row, column = position
    if quarter_turns == 1:
        row, column = width - 1 - column, row
    elif quarter_turns == 2:
        row, column = height - 1 - row, width - 1 - column
    elif quarter_turns == 3:
        row, column = column, height - 1 - row
    if reflected:
        transformed_width = height if quarter_turns % 2 else width
        column = transformed_width - 1 - column
    return row, column


def _position_distance(first: Position, second: Position) -> int:
    return abs(first[0] - second[0]) + abs(first[1] - second[1])


def _task_relation(
    first: LayoutRecord,
    second: LayoutRecord,
    transform: str,
    max_start_displacement: int,
) -> str | None:
    """Classify endpoint equivalence after aligning the first layout."""
    if (
        first.start is None
        or first.goal is None
        or second.start is None
        or second.goal is None
    ):
        return None

    transformed_start = transform_position(
        first.start,
        first.layout.shape,
        transform,
    )
    transformed_goal = transform_position(
        first.goal,
        first.layout.shape,
        transform,
    )
    if transformed_goal == second.goal:
        start_distance = _position_distance(
            transformed_start,
            second.start,
        )
        if start_distance == 0:
            return "same_task"
        if start_distance <= max_start_displacement:
            return "start_displacement"
    if transformed_start == second.goal:
        start_distance = _position_distance(
            transformed_goal,
            second.start,
        )
        if start_distance == 0:
            return "reversed_task"
        if start_distance <= max_start_displacement:
            return "reversed_start_displacement"
    return "different_task"


def _probe_coordinates(
    shape: tuple[int, int],
    probe_count: int,
    probe_bands: int,
    seed: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    height, width = shape
    count = min(probe_count, height * width)
    rng = np.random.default_rng(
        np.random.SeedSequence([seed, height, width])
    )
    return [
        np.divmod(
            rng.choice(height * width, count, replace=False),
            width,
        )
        for _ in range(probe_bands)
    ]


def _candidate_pairs(
    records: Sequence[LayoutRecord],
    *,
    probe_count: int,
    probe_bands: int,
    probe_seed: int,
) -> set[tuple[int, int]]:
    """Find likely near pairs using independent sampled-cell signatures.

    A pair is a candidate when at least one sampled band agrees exactly after
    one D4 alignment.  The final Hamming comparison remains authoritative.
    This keeps large, unrelated datasets from requiring an all-pairs scan.
    """
    if probe_count <= 0 or probe_bands <= 0:
        raise ValueError("probe_count and probe_bands must be positive.")

    signatures: dict[tuple[tuple[int, int], int, bytes], set[int]] = (
        defaultdict(set)
    )
    for record_index, record in enumerate(records):
        for _, transformed in spatial_transforms(record.layout):
            probe_sets = _probe_coordinates(
                transformed.shape,
                probe_count,
                probe_bands,
                probe_seed,
            )
            for band, (rows, columns) in enumerate(probe_sets):
                signature = transformed[rows, columns]
                key = (
                    transformed.shape,
                    band,
                    signature.tobytes(),
                )
                signatures[key].add(record_index)

    candidates: set[tuple[int, int]] = set()
    for record_indices in signatures.values():
        ordered = sorted(record_indices)
        for offset, first in enumerate(ordered):
            for second in ordered[offset + 1:]:
                candidates.add((first, second))
    return candidates


def detect_layout_matches(
    records: Sequence[LayoutRecord],
    *,
    max_cell_differences: int = 10,
    probe_count: int = 32,
    probe_bands: int = 16,
    probe_seed: int = 17,
    max_start_displacement: int = 1,
    exhaustive: bool = False,
) -> list[LayoutMatch]:
    """Detect exact, D4-equivalent, and near-duplicate layout pairs.

    Exact and D4-equivalent pairs are always found through canonical keys.
    Near pairs use sampled-cell candidate screening unless ``exhaustive`` is
    enabled.  The returned distance is the exact minimum Hamming distance over
    all D4 transforms, not an estimate.
    """
    if max_cell_differences < 0:
        raise ValueError("max_cell_differences must be non-negative.")
    if max_start_displacement < 0:
        raise ValueError("max_start_displacement must be non-negative.")
    if not records:
        return []

    canonical_groups: dict[
        tuple[tuple[int, int], bytes], list[int]
    ] = defaultdict(list)
    for index, record in enumerate(records):
        canonical_groups[canonical_layout_key(record.layout)].append(index)

    candidate_pairs: set[tuple[int, int]] = set()
    for group in canonical_groups.values():
        for offset, first in enumerate(group):
            for second in group[offset + 1:]:
                candidate_pairs.add((first, second))

    if exhaustive:
        for first in range(len(records)):
            for second in range(first + 1, len(records)):
                candidate_pairs.add((first, second))
    elif max_cell_differences > 0:
        candidate_pairs.update(
            _candidate_pairs(
                records,
                probe_count=probe_count,
                probe_bands=probe_bands,
                probe_seed=probe_seed,
            )
        )

    matches: list[LayoutMatch] = []
    for first, second in sorted(candidate_pairs):
        result = minimum_d4_hamming_distance(
            records[first].layout,
            records[second].layout,
        )
        if result is None or result[0] > max_cell_differences:
            continue
        distance, transform = result
        if distance == 0:
            kind = (
                "exact"
                if np.array_equal(
                    records[first].layout,
                    records[second].layout,
                )
                else "d4"
            )
        else:
            kind = "near"
        cell_count = int(np.prod(records[second].layout.shape))
        matches.append(
            LayoutMatch(
                first=first,
                second=second,
                kind=kind,
                cell_differences=distance,
                similarity=1.0 - distance / cell_count,
                transform=transform,
                task_relation=_task_relation(
                    records[first],
                    records[second],
                    transform,
                    max_start_displacement,
                ),
            )
        )
    return matches


def exact_d4_groups(
    records: Sequence[LayoutRecord],
) -> list[list[int]]:
    """Return groups containing layouts with the same D4 canonical key."""
    groups: dict[tuple[tuple[int, int], bytes], list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        groups[canonical_layout_key(record.layout)].append(index)
    return [group for group in groups.values() if len(group) > 1]
