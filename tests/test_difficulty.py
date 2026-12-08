import numpy as np
import pytest

from maze_rl.maze.difficulty import (
    generate_difficulty_split,
    opposing_steps,
    parse_bucket_quotas,
)
from maze_rl.maze.constructive import (
    ConstructiveConfig,
    _candidate_manhattan_values,
    _candidate_opposing_values,
    generate_constructive_split,
)
from maze_rl.maze.difficulty import DifficultyBucket
from maze_rl.maze.optimization_bounds import certified_induced_path_bounds


def test_parse_bucket_quotas_normalizes_and_orders_buckets():
    assert parse_bucket_quotas("3+=4,0=2,1-2=3") == {
        "0": 2,
        "1-2": 3,
        "3+": 4,
    }


def test_parse_bucket_quotas_rejects_overlapping_buckets():
    with pytest.raises(ValueError, match="must not overlap"):
        parse_bucket_quotas("0-2=1,2+=1")


def test_opposing_steps_is_determined_by_path_and_endpoints():
    assert opposing_steps(10, (0, 0), (2, 2)) == 3
    assert opposing_steps(4, (0, 0), (2, 2)) == 0


def test_11_by_11_has_certified_objective_and_opposing_bounds():
    bounds = certified_induced_path_bounds(11, 11)

    assert bounds is not None
    assert bounds.maximum_joint_objective == 150
    assert bounds.maximum_opposing_steps == 36
    assert bounds.path_length_at_joint_optimum == 76

    bucket = DifficultyBucket("6+", 6, None)
    assert max(_candidate_opposing_values(bucket, 11, 11)) == 36
    assert _candidate_manhattan_values(37, 11, 11) == []
    assert _candidate_manhattan_values(36, 11, 11) == [1, 2, 3, 4]


def test_generate_difficulty_split_meets_exact_quotas():
    split = generate_difficulty_split(
        bucket_quotas={"0": 4, "1+": 4},
        height=7,
        width=7,
        wall_probability=0.25,
        min_path_length=1,
        tasks_per_layout=4,
        seed=42,
        max_layout_attempts=2_000,
    )

    assert len(split.starts) == 8
    assert split.metadata["difficulty_bucket_counts"] == {
        "0": 4,
        "1+": 4,
    }
    assert np.array_equal(
        np.sort(np.unique(split.bucket_labels, return_counts=True)[1]),
        np.asarray([4, 4]),
    )
    assert np.all(split.opposing_steps >= 0)
    assert np.all(split.opposing_fractions >= 0)


def test_constructive_split_meets_quotas_with_both_decorators():
    split = generate_constructive_split(
        bucket_quotas={"0": 2, "1+": 2},
        height=5,
        width=5,
        seed=42,
        max_task_attempts=1_000,
        config=ConstructiveConfig(
            decoration_mode="both",
            decoration_open_probability=0.2,
            region_growth_probability=0.3,
            region_attempts=4,
            max_region_size=4,
            endpoint_attempts=32,
            path_search_budget=5_000,
            template_attempts=2,
        ),
    )

    assert len(split.starts) == 4
    assert split.metadata["difficulty_bucket_counts"] == {
        "0": 2,
        "1+": 2,
    }
    assert len(np.unique(split.layouts.reshape(4, -1), axis=0)) == 4
