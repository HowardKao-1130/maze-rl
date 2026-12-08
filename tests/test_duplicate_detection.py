from __future__ import annotations

import numpy as np

from maze_rl.maze.duplicate_detection import (
    LayoutRecord,
    detect_layout_matches,
    minimum_d4_hamming_distance,
    transform_position,
)


def records(*layouts: np.ndarray) -> list[LayoutRecord]:
    return [
        LayoutRecord("test.npz", index, layout)
        for index, layout in enumerate(layouts)
    ]


def test_minimum_distance_finds_d4_equivalence():
    layout = np.array(
        [
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [1, 0, 0, 0],
        ],
        dtype=np.uint8,
    )
    transformed = np.fliplr(np.rot90(layout))

    assert minimum_d4_hamming_distance(layout, transformed) == (0, "rotate_90_reflect")


def test_detector_reports_exact_d4_and_near_pairs():
    layout = np.array(
        [
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [1, 0, 0, 0],
            [0, 0, 0, 1],
        ],
        dtype=np.uint8,
    )
    rotated = np.rot90(layout)
    near = layout.copy()
    near[0, 0] = 1

    matches = detect_layout_matches(
        records(layout, layout.copy(), rotated, near),
        max_cell_differences=1,
        probe_count=16,
        exhaustive=True,
    )

    kinds = {(match.first, match.second): match.kind for match in matches}
    assert kinds[(0, 1)] == "exact"
    assert kinds[(0, 2)] == "d4"
    assert kinds[(0, 3)] == "near"


def test_detector_does_not_report_pairs_over_distance_limit():
    first = np.zeros((5, 5), dtype=np.uint8)
    second = first.copy()
    second[0, 0] = 1
    second[0, 1] = 1

    assert detect_layout_matches(
        records(first, second),
        max_cell_differences=1,
        exhaustive=True,
    ) == []


def test_default_screening_finds_a_small_near_pair():
    first = np.random.default_rng(4).integers(
        0,
        2,
        size=(11, 11),
        dtype=np.uint8,
    )
    second = first.copy()
    second[0, 0] ^= 1

    matches = detect_layout_matches(
        records(first, second),
        max_cell_differences=1,
    )

    assert len(matches) == 1
    assert matches[0].kind == "near"
    assert matches[0].cell_differences == 1


def test_task_matching_allows_start_perturbation_and_reversal():
    layout = np.zeros((5, 5), dtype=np.uint8)
    first = LayoutRecord(
        "failure_runs.jsonl",
        1,
        layout,
        record_id="first",
        start=(0, 0),
        goal=(4, 4),
    )
    perturbed = LayoutRecord(
        "failure_runs.jsonl",
        2,
        layout,
        record_id="perturbed",
        start=(0, 1),
        goal=(4, 4),
    )
    reversed_task = LayoutRecord(
        "failure_runs.jsonl",
        3,
        layout,
        record_id="reversed",
        start=(4, 4),
        goal=(0, 0),
    )

    matches = detect_layout_matches(
        [first, perturbed, reversed_task],
        max_cell_differences=0,
        exhaustive=True,
    )

    relations = {
        (match.first, match.second): match.task_relation
        for match in matches
    }
    assert relations[(0, 1)] == "start_perturbation"
    assert relations[(0, 2)] == "reversed_task"


def test_task_matching_transforms_positions_with_the_layout():
    shape = (3, 5)
    position = (0, 1)

    assert transform_position(position, shape, "rotate_90") == (3, 0)
    assert transform_position(position, shape, "rotate_90_reflect") == (3, 2)
