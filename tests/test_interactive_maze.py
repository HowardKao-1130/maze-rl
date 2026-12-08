from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace

from matplotlib.backend_bases import ResizeEvent
import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch

from maze_rl.envs.maze_env import MazeEnv
from scripts.interactive_maze import (
    AGENT_PANEL_POSITIONS,
    AvailableAgent,
    InteractiveMazeApp,
    TaskRowTextBox,
    TARGET_ALGORITHMS,
    VALUE_FRAME_INTERVAL_MS,
    discover_available_agents,
    load_recorded_task,
    load_random_v3_task,
    parse_args,
)


def test_interactive_cli_defaults_to_11_by_11():
    args = parse_args([])

    assert args.height == 11
    assert args.width == 11


def test_interactive_cli_accepts_custom_dimensions():
    args = parse_args(
        [
            "--height",
            "7",
            "--width",
            "13",
        ]
    )

    assert (args.height, args.width) == (7, 13)


def test_interactive_cli_accepts_algorithm_filter():
    args = parse_args(["--algo", "ppo"])

    assert args.algorithm == "ppo"


def test_interactive_cli_accepts_value_visualization():
    args = parse_args(["--value"])

    assert args.value


def test_value_visualization_uses_a_slower_animation_interval():
    app = object.__new__(InteractiveMazeApp)
    app.args = SimpleNamespace(interval=250, value=True)

    assert app._animation_interval() == 400
    assert app._animation_interval() == VALUE_FRAME_INTERVAL_MS


def test_animation_speed_slider_updates_running_timer():
    class FakeTimer:
        def __init__(self):
            self.interval = None

        def setInterval(self, interval):
            self.interval = interval

    app = object.__new__(InteractiveMazeApp)
    app.args = SimpleNamespace(interval=250, value=True)
    app.inference_timer = FakeTimer()
    app.figure = SimpleNamespace(
        canvas=SimpleNamespace(draw_idle=lambda: None)
    )

    app._on_animation_speed_changed(400)

    assert app.inference_timer.interval == VALUE_FRAME_INTERVAL_MS


def test_animation_interval_uses_slider_value():
    app = object.__new__(InteractiveMazeApp)
    app.args = SimpleNamespace(interval=250, value=True)
    app.animation_slider = SimpleNamespace(val=500)

    assert app._animation_interval() == 500


@pytest.mark.parametrize(
    ("transform", "expected_layout", "expected_start", "expected_goal"),
    (
        (
            "rotate",
            np.asarray([[0, 1], [1, 0], [0, 0]], dtype=np.uint8),
            (2, 0),
            (1, 1),
        ),
        (
            "flip",
            np.asarray([[0, 1, 0], [1, 0, 0]], dtype=np.uint8),
            (0, 2),
            (1, 1),
        ),
        (
            "invert",
            np.asarray([[0, 1, 0], [0, 0, 1]], dtype=np.uint8),
            (1, 1),
            (0, 0),
        ),
    ),
)
def test_task_transforms_update_layout_and_positions(
    transform,
    expected_layout,
    expected_start,
    expected_goal,
):
    app = object.__new__(InteractiveMazeApp)
    app.args = SimpleNamespace(height=2, width=3)
    app.maze = np.asarray([[0, 1, 0], [0, 0, 1]], dtype=np.uint8)
    app.start = (0, 0)
    app.goal = (1, 1)
    app.panel_states = []
    app.source_axis = object()
    app.agent_cache = {}
    app.preloaded_agents = {}
    app._invalidate_runs = lambda: None
    app._configure_grid_axis = lambda _axis: None
    app._render_source = lambda: None
    app._preload_agents = lambda: None
    app.status_text = SimpleNamespace(set_text=lambda _text: None)
    app.figure = SimpleNamespace(
        canvas=SimpleNamespace(draw_idle=lambda: None)
    )

    app._transform_task(transform)

    assert np.array_equal(app.maze, expected_layout)
    assert app.start == expected_start
    assert app.goal == expected_goal
    assert (app.args.height, app.args.width) == app.maze.shape


def test_current_inference_returns_action_values():
    app = object.__new__(InteractiveMazeApp)

    def fake_q_values(observations):
        scores = torch.zeros((observations.shape[0], 4))
        scores[:, 2] = 1.0
        scores[:, 3] = 2.0
        return scores

    state = SimpleNamespace(
        current_observation=np.zeros((3, 2, 2), dtype=np.float32),
        agent=SimpleNamespace(
            device=torch.device("cpu"),
            online_network=fake_q_values,
        ),
        algorithm="dqn",
    )

    action, values = app._infer_current_action(state)

    assert action == 3
    assert np.array_equal(values, np.asarray([0.0, 0.0, 1.0, 2.0]))


def test_value_grid_uses_same_yellow_for_each_valid_action_cell():
    app = object.__new__(InteractiveMazeApp)
    state = SimpleNamespace(
        layout=np.zeros((3, 3), dtype=np.uint8),
        start=(0, 0),
        goal=(2, 2),
        agent_position=(1, 1),
        current_action_values=np.asarray([0.0, 1.0, 2.0, 3.0]),
        value_position=(1, 1),
    )

    grid = app._render_current_value_grid(state)

    assert np.allclose(grid[0, 1], (1.0, 1.0, 0.0))
    assert np.allclose(grid[1, 2], (1.0, 1.0, 0.0))


def test_action_ranks_order_highest_value_first():
    app = object.__new__(InteractiveMazeApp)

    ranks = app._action_ranks(np.asarray([0.0, 1.0, 2.0, 3.0]))

    assert np.array_equal(ranks, np.asarray([4, 3, 2, 1]))


def test_interactive_cli_rejects_non_positive_dimensions():
    with pytest.raises(SystemExit):
        parse_args(
            [
                "--height",
                "0",
            ]
        )


def test_discover_available_agents_uses_completed_tier_checkpoints(
    tmp_path,
):
    training_root = (
        tmp_path
        / "runs"
        / "dnn"
        / "v1_dataset_2000x200x200_t5_seed42"
        / "training"
        / "dqn"
        / "cnn-baseline"
        / "run-20261208-000001"
    )
    complete_dir = training_root
    complete_dir.mkdir(parents=True)
    (complete_dir / "best_checkpoint.pt").touch()
    (complete_dir / "run.json").write_text(
        json.dumps(
            {
                "status": "early_stopped",
                "phase": "training",
                "algorithm": "dqn",
                "model_variant": "cnn-baseline",
            }
        )
    )

    running_dir = training_root / "ppo"
    running_dir = (
        tmp_path
        / "runs"
        / "dnn"
        / "v1_dataset_2000x200x200_t5_seed42"
        / "training"
        / "ppo"
        / "cnn-baseline"
        / "run-20261208-000002"
    )
    running_dir.mkdir(parents=True)
    (running_dir / "best_checkpoint.pt").touch()
    (running_dir / "run.json").write_text(
        json.dumps(
            {
                "status": "running",
                "phase": "training",
                "algorithm": "ppo",
                "model_variant": "cnn-baseline",
            }
        )
    )

    agents = discover_available_agents(tmp_path)

    assert [agent.name for agent in agents] == ["dqn_v1"]


def test_discover_available_agents_prefers_latest_completed_generation(
    tmp_path,
):
    for dataset_name, status in (
        ("v1_dataset_2000x200x200_t5_seed42", "early_stopped"),
        ("v2_dataset_5000x500x500_t5_seed42", "early_stopped"),
        (
            "v3_dataset_5000x500x500_t5_seed42_stratified_s00_m60_l40_dedupe050",
            "early_stopped",
        ),
    ):
        training_root = (
            tmp_path
            / "runs"
            / "dnn"
            / dataset_name
            / "training"
            / "dqn"
            / "cnn-baseline"
            / "run-20261208-000001"
        )
        training_root.mkdir(parents=True)
        (training_root / "best_checkpoint.pt").touch()
        (training_root / "run.json").write_text(
            json.dumps(
                {
                    "status": status,
                    "phase": "training",
                    "algorithm": "dqn",
                    "model_variant": "cnn-baseline",
                }
            )
        )

    agents = discover_available_agents(tmp_path)

    assert [agent.name for agent in agents] == ["dqn_v3"]


def test_discover_available_agents_lists_all_versions_for_algorithm(
    tmp_path,
):
    for dataset_name in (
        "v1_dataset_2000x200x200_t5_seed42",
        "v4_handcrafted_augmented",
        "v4_handcrafted_mixed_es",
        "v10_future_dataset",
    ):
        training_root = (
            tmp_path
            / "runs"
            / "dnn"
            / dataset_name
            / "training"
            / "ppo"
            / "cnn-baseline"
            / "run-20261208-000001"
        )
        training_root.mkdir(parents=True)
        (training_root / "best_checkpoint.pt").touch()
        (training_root / "run.json").write_text(
            json.dumps(
                {
                    "status": "early_stopped",
                    "phase": "training",
                    "algorithm": "ppo",
                    "model_variant": "cnn-baseline",
                }
            )
        )

    agents = discover_available_agents(tmp_path, algorithm="ppo")

    assert [agent.name for agent in agents] == [
        "ppo_v1",
        "ppo_v4_handcrafted_augmented",
        "ppo_v4_handcrafted_mixed_es",
        "ppo_v10",
    ]


def test_discover_available_agents_includes_finetuning_lineages(
    tmp_path,
):
    base_dir = (
        tmp_path
        / "runs"
        / "dnn"
        / "v3_base"
        / "training"
        / "ppo"
        / "cnn-residual-l4"
        / "run-base"
    )
    augmented_dir = (
        tmp_path
        / "runs"
        / "dnn"
        / "v4_handcrafted_augmented"
        / "finetuning"
        / "ppo"
        / "cnn-residual-l4"
        / "run-augmented"
    )
    mixed_dir = (
        tmp_path
        / "runs"
        / "dnn"
        / "v4_handcrafted_mixed_es"
        / "finetuning"
        / "ppo"
        / "cnn-residual-l4"
        / "run-mixed"
    )
    for run_dir, dataset_name, phase, parent_checkpoint in (
        (base_dir, "v3_base", "training", None),
        (
            augmented_dir,
            "v4_handcrafted_augmented",
            "finetuning",
            str(base_dir / "best_checkpoint.pt"),
        ),
        (
            mixed_dir,
            "v4_handcrafted_mixed_es",
            "finetuning",
            str(base_dir / "best_checkpoint.pt"),
        ),
    ):
        run_dir.mkdir(parents=True)
        (run_dir / "best_checkpoint.pt").touch()
        initialization = (
            {"mode": "checkpoint", "parent_checkpoint": parent_checkpoint}
            if parent_checkpoint is not None
            else "unknown"
        )
        (run_dir / "run.json").write_text(
            json.dumps(
                {
                    "status": "early_stopped",
                    "phase": phase,
                    "algorithm": "ppo",
                    "dataset": {"name": dataset_name},
                    "model_variant": "cnn-residual-l4",
                    "run_id": run_dir.name,
                    "initialization": initialization,
                }
            )
        )

    agents = discover_available_agents(tmp_path, algorithm="ppo")

    assert [agent.name for agent in agents] == [
        "ppo_v3",
        "ppo_v4_handcrafted_augmented_finetuned",
        "ppo_v4_handcrafted_mixed_es_finetuned",
    ]
    assert agents[1].dataset_name == "v4_handcrafted_augmented"
    assert agents[1].phase == "finetuning"
    assert agents[1].parent_checkpoint == str(
        base_dir / "best_checkpoint.pt"
    )


def test_load_random_v3_task_uses_requested_split(tmp_path):
    dataset_dir = (
        tmp_path
        / "data"
        / "datasets"
        / "v3_dataset_5000x500x500_t5_seed42_stratified_s00_m60_l40_dedupe050"
    )
    dataset_dir.mkdir(parents=True)
    (dataset_dir / "metadata.json").write_text(
        json.dumps({"stratify": True})
    )
    layout = np.zeros((1, 3, 3), dtype=np.uint8)
    starts = np.asarray([[0, 0]])
    goals = np.asarray([[2, 2]])
    common = {
        "layouts": layout,
        "layout_indices": np.asarray([0]),
        "seeds": np.asarray([42]),
        "starts": starts,
        "goals": goals,
    }
    np.savez(dataset_dir / "train_tune.npz", **common)
    np.savez(dataset_dir / "validation_natural.npz", **common)

    train_task = load_random_v3_task("train", tmp_path)
    val_task = load_random_v3_task("val", tmp_path)

    assert train_task.source.name == "train_tune.npz"
    assert val_task.source.name == "validation_natural.npz"
    assert train_task.start == (0, 0)
    assert train_task.goal == (2, 2)
    assert np.array_equal(train_task.layout, layout[0])


def test_load_random_v3_task_rejects_unknown_split(tmp_path):
    with pytest.raises(ValueError, match="train.*val"):
        load_random_v3_task("test", tmp_path)


def test_load_recorded_task_uses_one_based_log_row(tmp_path):
    failure_log_path = tmp_path / "failure_runs.jsonl"
    records = [
        {
            "maze": {
                "layout": [[0, 0], [0, 0]],
                "start": [0, 0],
                "goal": [1, 1],
            }
        },
        {
            "maze": {
                "layout": [[0, 1], [0, 0]],
                "start": [1, 0],
                "goal": [1, 1],
            }
        },
    ]
    failure_log_path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )

    task = load_recorded_task(2, failure_log_path)

    assert task.source == failure_log_path
    assert task.start == (1, 0)
    assert task.goal == (1, 1)
    assert np.array_equal(task.layout, np.asarray([[0, 1], [0, 0]]))


def test_load_recorded_task_rejects_invalid_row_and_missing_row(tmp_path):
    failure_log_path = tmp_path / "failure_runs.jsonl"
    failure_log_path.write_text("{}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="positive integer"):
        load_recorded_task(0, failure_log_path)
    with pytest.raises(ValueError, match="does not contain a maze config"):
        load_recorded_task(1, failure_log_path)
    with pytest.raises(IndexError, match="no row 2"):
        load_recorded_task(2, failure_log_path)


def test_task_row_textbox_handles_resize_events():
    figure, axis = plt.subplots()
    try:
        TaskRowTextBox(axis, "Log row: ", initial="1")
        figure.canvas.callbacks.process(
            "resize_event",
            ResizeEvent("resize_event", figure.canvas),
        )
    finally:
        plt.close(figure)


def test_maze_env_can_be_created_from_arrays():
    maze = np.zeros((3, 4), dtype=np.uint8)
    env = MazeEnv.from_arrays(
        maze,
        start=(0, 0),
        goal=(2, 3),
    )

    observation, _ = env.reset()

    assert observation.shape == (3, 3, 4)
    assert env.agent_position == (0, 0)
    assert env.goal_position == (2, 3)

    observation, _, terminated, truncated, _ = env.step(3)

    assert observation.shape == (3, 3, 4)
    assert not terminated
    assert not truncated


def test_reset_run_handles_completed_animation():
    class FakeTimer:
        def __init__(self):
            self.stop_count = 0

        def stop(self):
            self.stop_count += 1

    app = object.__new__(InteractiveMazeApp)
    app.inference_timer = FakeTimer()
    app.panel_states = []
    app.current_run_record = None
    app.status_text = SimpleNamespace(set_text=lambda _text: None)
    app.figure = SimpleNamespace(
        canvas=SimpleNamespace(draw_idle=lambda: None)
    )

    app._reset_run()

    assert app.inference_timer is None
    assert app.status_text is not None


def test_wall_drag_paints_the_interpolated_cursor_segment():
    app = object.__new__(InteractiveMazeApp)
    app.maze = np.zeros((5, 5), dtype=np.uint8)
    app.start = (0, 0)
    app.goal = (4, 4)

    changed = app._paint_wall_segment((1, 0), (3, 4))

    assert changed
    assert app.maze[1, 0] == 1
    assert app.maze[2, 2] == 1
    assert app.maze[3, 4] == 1


def test_wall_drag_erases_the_interpolated_cursor_segment():
    app = object.__new__(InteractiveMazeApp)
    app.maze = np.zeros((5, 5), dtype=np.uint8)
    app.maze[1, 0] = 1
    app.maze[1, 1] = 1
    app.maze[2, 2] = 1
    app.maze[2, 3] = 1
    app.maze[3, 4] = 1
    app.start = (0, 0)
    app.goal = (4, 4)

    changed = app._paint_wall_segment((1, 0), (3, 4), wall_value=0)

    assert changed
    assert app.maze[1, 0] == 0
    assert app.maze[2, 2] == 0
    assert app.maze[3, 4] == 0


def test_wall_drag_never_overwrites_start_or_goal():
    app = object.__new__(InteractiveMazeApp)
    app.maze = np.zeros((5, 5), dtype=np.uint8)
    app.start = (0, 0)
    app.goal = (4, 4)

    app._paint_wall_segment(app.start, app.goal)

    assert app.maze[app.start] == 0
    assert app.maze[app.goal] == 0


@pytest.mark.parametrize(
    ("mode", "position", "attribute"),
    (
        ("Start", (0, 1), "start"),
        ("Goal", (2, 2), "goal"),
    ),
)
def test_repositioning_start_or_goal_switches_back_to_wall_mode(
    mode,
    position,
    attribute,
):
    app = object.__new__(InteractiveMazeApp)
    app.args = SimpleNamespace(height=3, width=3)
    app.maze = np.zeros((3, 3), dtype=np.uint8)
    app.start = (0, 0)
    app.goal = (2, 1)
    app.mode = mode
    app.source_axis = object()
    app.mode_radio = SimpleNamespace(
        set_active=lambda index: setattr(app, "mode", "Wall")
    )
    app.figure = SimpleNamespace(
        canvas=SimpleNamespace(draw_idle=lambda: None)
    )
    app._invalidate_runs_for_edit = lambda: None
    app._render_source = lambda: None

    event = SimpleNamespace(
        button=1,
        inaxes=app.source_axis,
        xdata=position[1],
        ydata=position[0],
    )
    app._on_grid_click(event)

    assert getattr(app, attribute) == position
    assert app.mode == "Wall"


def test_fill_walls_preserves_start_and_goal():
    app = object.__new__(InteractiveMazeApp)
    app.maze = np.zeros((3, 4), dtype=np.uint8)
    app.start = (0, 0)
    app.goal = (2, 3)
    app._invalidate_runs = lambda: None
    app._render_source = lambda: None
    app.status_text = SimpleNamespace(set_text=lambda _text: None)
    app.figure = SimpleNamespace(
        canvas=SimpleNamespace(draw_idle=lambda: None)
    )

    app._fill_walls(None)

    editable = np.ones_like(app.maze, dtype=bool)
    editable[app.start] = False
    editable[app.goal] = False
    assert np.all(app.maze[editable] == 1)
    assert app.maze[app.start] == 0
    assert app.maze[app.goal] == 0


def test_source_title_reports_optimal_steps():
    app = object.__new__(InteractiveMazeApp)
    app.maze = np.zeros((3, 4), dtype=np.uint8)
    app.start = (0, 0)
    app.goal = (2, 3)

    assert app._source_title() == "Build maze (0, 0) (optimal: 5 steps)"

    app.maze[1, :] = 1
    assert app._source_title() == (
        "Build maze (0, 0) (optimal: unavailable)"
    )


def test_task_key_treats_reversed_start_and_goal_as_the_same_task():
    layout = np.asarray([[0, 1, 0], [0, 0, 0]], dtype=np.uint8)

    assert InteractiveMazeApp._task_key(layout, (0, 0), (1, 2)) == (
        InteractiveMazeApp._task_key(layout, (1, 2), (0, 0))
    )


def test_load_recorded_failure_keys_canonicalizes_legacy_task_keys(tmp_path):
    failure_log_path = tmp_path / "failure_runs.jsonl"
    layout = [[0, 1, 0], [0, 0, 0]]
    legacy_task = {
        "layout": layout,
        "start": [1, 2],
        "goal": [0, 0],
    }
    legacy_task_key = hashlib.sha256(
        json.dumps(
            legacy_task,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    legacy_record = {
        "task_key": legacy_task_key,
        "maze": {
            "layout": layout,
            "start": [1, 2],
            "goal": [0, 0],
        },
        "agents": {
            "failed": [{"algorithm": "dqn", "version": "v1"}],
        },
    }
    failure_log_path.write_text(json.dumps(legacy_record) + "\n")

    app = object.__new__(InteractiveMazeApp)
    app.failure_log_path = failure_log_path

    expected_key = (
        InteractiveMazeApp._task_key(
            np.asarray(layout, dtype=np.uint8),
            (1, 2),
            (0, 0),
        )
        + ":dqn:v1"
    )

    assert app._load_recorded_failure_keys() == {expected_key}


def test_inference_record_persists_failed_agent_and_maze_data(tmp_path):
    app = object.__new__(InteractiveMazeApp)
    app.failure_log_path = tmp_path / "nested" / "failure_runs.jsonl"
    app.recorded_failure_keys = set()
    app.current_run_record = {
        "schema_version": 2,
        "run_id": "test-run",
        "started_at": "2026-01-01T00:00:00+00:00",
        "task_key": InteractiveMazeApp._task_key(
            np.asarray([[0, 1, 0], [0, 0, 0]], dtype=np.uint8),
            (0, 0),
            (1, 2),
        ),
        "maze": {
            "height": 2,
            "width": 3,
            "layout": [[0, 1, 0], [0, 0, 0]],
            "start": [0, 0],
            "goal": [1, 2],
            "optimal_steps": 3,
        },
        "agents": {
            "failed": [],
            "reserved": ["grpo"],
        },
    }
    app.status_text = SimpleNamespace(set_text=lambda _text: None)
    app.figure = SimpleNamespace(
        canvas=SimpleNamespace(draw_idle=lambda: None)
    )
    state = SimpleNamespace(
        option=AvailableAgent(
            "dqn_v1",
            "dqn",
            "low",
            tmp_path / "dqn.pt",
        ),
        rollout_actions=[1, 3],
        rollout_positions=[(0, 0), (0, 1), (1, 1)],
    )

    app._record_panel_outcome(state, "loop")
    first_record = json.loads(
        json.dumps(app.current_run_record)
    )
    app._persist_inference_record("completed")
    first_record["maze"]["start"], first_record["maze"]["goal"] = (
        first_record["maze"]["goal"],
        first_record["maze"]["start"],
    )
    first_record["task_key"] = InteractiveMazeApp._task_key(
        np.asarray(first_record["maze"]["layout"], dtype=np.uint8),
        tuple(first_record["maze"]["start"]),
        tuple(first_record["maze"]["goal"]),
    )
    app.current_run_record = first_record
    app._persist_inference_record("completed")

    records = [
        json.loads(line)
        for line in app.failure_log_path.read_text(
            encoding="utf-8"
        ).splitlines()
    ]
    assert len(records) == 1
    record = records[0]
    assert record["maze"]["layout"] == [[0, 1, 0], [0, 0, 0]]
    assert record["agents"]["reserved"] == ["grpo"]
    assert record["agents"]["failed"][0]["algorithm"] == "dqn"
    assert record["agents"]["failed"][0]["version"] == "v1"
    assert record["agents"]["failed"][0]["result"] == "loop"
    assert "tier" not in record["agents"]["failed"][0]
    assert "actions" not in record["agents"]["failed"][0]
    assert "positions" not in record["agents"]["failed"][0]


def test_agent_panels_have_requested_order_and_positions():
    assert TARGET_ALGORITHMS == ("a2c", "dqn", "grpo", "ppo", "reinforce")
    assert AGENT_PANEL_POSITIONS == (
        (0, 1),
        (0, 2),
        (1, 0),
        (1, 1),
        (1, 2),
    )
