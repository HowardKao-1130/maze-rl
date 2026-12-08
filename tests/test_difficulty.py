import numpy as np
import pytest

from maze_rl.maze.difficulty import (
    generate_difficulty_split,
    opposing_steps,
    parse_bucket_quotas,
)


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
