from pathlib import Path

import numpy as np
import pytest

from maze_rl.maze.constructive import (
    ConstructiveConfig,
    decorate_constructed_maze,
    parse_decoration_recipe_weights,
)
from maze_rl.maze.constructive_plan import (
    build_constructive_plan,
    generate_constructive_split_from_plan,
    load_constructive_plan,
    save_constructive_plan,
)
from maze_rl.maze.pathfinding import shortest_path_length


def test_constructive_plan_finds_multiple_backbones_and_round_trips(
    tmp_path: Path,
):
    plan = build_constructive_plan(
        bucket_labels=("0",),
        height=3,
        width=3,
        seed=42,
        backbones_per_pair=2,
        candidate_attempts_per_pair=4,
        config=ConstructiveConfig(
            endpoint_attempts=16,
            path_search_budget=500,
            template_attempts=1,
        ),
    )

    assert plan.pair_count > 0
    assert plan.backbone_count > 0
    assert all(
        record["status"] in {"verified", "partial", "not_found_within_budget"}
        for record in plan.pair_records
    )

    json_path, npz_path = save_constructive_plan(plan, tmp_path / "plan")
    loaded = load_constructive_plan(json_path)

    assert npz_path.exists()
    assert loaded.height == plan.height
    assert loaded.width == plan.width
    assert loaded.pair_records == plan.pair_records
    assert np.array_equal(loaded.layouts, plan.layouts)
    assert np.array_equal(loaded.paths, plan.paths)
    assert np.array_equal(loaded.opposing_steps, plan.opposing_steps)


def test_generation_from_plan_honors_reviewed_pair_quota():
    plan = build_constructive_plan(
        bucket_labels=("0",),
        height=3,
        width=3,
        seed=42,
        backbones_per_pair=2,
        candidate_attempts_per_pair=4,
        config=ConstructiveConfig(
            endpoint_attempts=16,
            path_search_budget=500,
            template_attempts=1,
        ),
    )
    pair = next(
        record for record in plan.pair_records if record["verified_backbones"] >= 2
    )

    split = generate_constructive_split_from_plan(
        plan=plan,
        bucket_quotas={"0": 2},
        pair_quotas={str(pair["key"]): 2},
        seed=42,
        config=ConstructiveConfig(decoration_mode="none"),
    )

    assert len(split.layouts) == 2
    assert split.metadata["pair_quotas"] == {str(pair["key"]): 2}


def test_decoration_recipe_weights_and_full_proposal_preserve_target():
    assert parse_decoration_recipe_weights("none=0.1,both=0.9") == (
        ("none", 0.1),
        ("both", 0.9),
    )
    maze = np.ones((3, 3), dtype=np.uint8)
    path = [(0, 0), (0, 1), (1, 1), (1, 2)]
    for row, column in path:
        maze[row, column] = 0

    decorate_constructed_maze(
        maze,
        path,
        (0, 0),
        (1, 2),
        3,
        np.random.default_rng(42),
        ConstructiveConfig(
            decoration_recipe_weights=(("both", 1.0),),
            decoration_open_probability_min=1.0,
            decoration_open_probability_max=1.0,
            region_growth_probability_min=0.1,
            region_growth_probability_max=0.9,
            region_attempts_min=1,
            region_attempts_max=3,
            max_region_size_min=1,
            max_region_size_max=4,
        ),
    )

    assert shortest_path_length(maze, (0, 0), (1, 2)) == 3


def test_constructive_plan_checkpoint_can_resume(tmp_path: Path):
    checkpoint = tmp_path / "plan-checkpoint"
    config = ConstructiveConfig(
        endpoint_attempts=8,
        path_search_budget=300,
        template_attempts=1,
    )

    def interrupt_after_first_pair(event):
        if event.get("phase") == "plan" and event["pair_index"] == 2:
            raise RuntimeError("simulated interruption")

    with pytest.raises(RuntimeError, match="simulated interruption"):
        build_constructive_plan(
            bucket_labels=("0",),
            height=3,
            width=3,
            seed=42,
            backbones_per_pair=1,
            candidate_attempts_per_pair=2,
            config=config,
            progress_callback=interrupt_after_first_pair,
            checkpoint_path=checkpoint,
        )

    partial = load_constructive_plan(checkpoint.with_suffix(".json"))
    assert partial.metadata["checkpoint"]["complete"] is False
    assert partial.pair_count == 1

    resumed = build_constructive_plan(
        bucket_labels=("0",),
        height=3,
        width=3,
        seed=42,
        backbones_per_pair=1,
        candidate_attempts_per_pair=2,
        config=config,
        checkpoint_path=checkpoint,
        resume=True,
    )
    assert resumed.metadata["checkpoint"]["complete"] is True
    assert resumed.pair_count == 4

