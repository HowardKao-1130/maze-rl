from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
import random
from types import SimpleNamespace

import numpy as np
import pytest

import torch

from maze_rl.agents.q_learning import QLearningAgent
from maze_rl.training.metrics import EpisodeMetrics
from maze_rl.training.plots import plot_validation_metrics
from scripts.generate_dataset import (
    main as generate_dataset_main,
    parse_args as parse_dataset_args,
    tuning_layout_count,
)
from scripts.evaluate import default_checkpoint_path
from scripts.evaluate import (
    best_trial_checkpoint_path,
    checkpoint_network_configuration,
    default_rollout_animation_output_dir,
    default_tuning_results_path,
    evaluation_episode_plan,
    evaluation_csv_rows,
    infer_dataset_label,
    parse_args as parse_evaluate_args,
    same_layout_dataset_for,
)
from scripts.open_q_video import q_video_path
from scripts.open_tensorboard import (
    build_tensorboard_command,
    default_tensorboard_dir,
    latest_event_file,
    latest_logdir,
)
from scripts.train import (
    HierarchicalTaskSampler,
    agent_initialization_state_dict,
    agent_training_state_dict,
    apply_default_best_config,
    append_validation_csv,
    apply_resume_training_state_defaults,
    apply_retroactive_resume_metadata,
    configure_initial_checkpoint,
    configure_reproducibility,
    dataset_bundle_dir_for_reference,
    default_experiment_run_parent_dir,
    effective_early_stopping_patience,
    format_task_selection_pass_task_progress_message,
    format_training_epoch_progress_message,
    format_initialization_progress_message,
    format_validation_progress_message,
    initialization_metric_splits,
    load_best_config_overrides,
    load_agent_initialization_state,
    load_initial_checkpoint_best_config_overrides,
    load_agent_training_state,
    load_initial_checkpoint_into_agent,
    load_neural_checkpoint_payload,
    load_runtime_rng_state,
    load_training_state,
    log_tensorboard_episode,
    log_tensorboard_epoch,
    log_tensorboard_optimization_epoch,
    log_tensorboard_training_round,
    neural_hyperparameters_from_args,
    optimization_epochs_for_round,
    parse_args as parse_train_args,
    replay_early_stopping_from_validation_metrics,
    resolve_best_config_path,
    rollout_group_size_for_algorithm,
    resume_training_state_allowed_mismatches,
    resolve_dataset_bundle_args,
    remove_existing_training_output,
    save_neural_checkpoint_state,
    save_training_state,
    should_record_train_greedy_validation,
    should_validate_epoch,
    should_stop_early,
    task_batch_size_for_algorithm,
    task_selection_passes_for_budget,
    tensorboard_default_enabled,
    training_summary_status,
    training_state_metadata,
    validate_training_state_metadata,
    validate_neural_hyperparameters,
    resolve_training_run_directory,
    training_output_paths,
)
from scripts.run_layout import (
    FINETUNING_PHASE,
    TRAINING_PHASE,
    create_run_directory,
    load_run_manifest,
    model_variant_name,
    run_parent_directory,
    write_run_manifest,
)


class RecordingWriter:
    def __init__(self) -> None:
        self.scalars = []
        self.flush_count = 0

    def add_scalar(
        self,
        tag,
        value,
        step,
    ):
        self.scalars.append(
            (
                tag,
                value,
                step,
            )
        )

    def flush(self):
        self.flush_count += 1


class EpsilonAgent:
    epsilon = 0.25


class EntropyAgent:
    entropy_coefficient = 0.05


def make_metrics(
    episode: int = 3,
    epoch: int = 2,
) -> EpisodeMetrics:
    return EpisodeMetrics(
        episode=episode,
        epoch=epoch,
        task_index=0,
        layout_index=0,
        episode_return=1.5,
        steps=7,
        internal_updates=4,
        success=True,
        wall_collisions=1,
        optimal_path_length=5,
        path_efficiency=5 / 7,
        loss=0.3,
        policy_loss=0.2,
        value_loss=0.1,
        entropy=0.9,
        mean_advantage=0.05,
    )


def write_complete_run(
    root: Path,
    dataset_name: str,
    algorithm: str,
    *,
    phase: str = "training",
) -> Path:
    variant = (
        "tabular"
        if algorithm == "q_learning"
        else "cnn-baseline"
    )
    checkpoint_name = (
        "checkpoint.pkl"
        if algorithm == "q_learning"
        else "best_checkpoint.pt"
    )
    run_dir = (
        root
        / dataset_name
        / phase
        / algorithm
        / variant
        / "run-20261208-000001"
    )
    run_dir.mkdir(parents=True)
    (run_dir / checkpoint_name).touch()
    (run_dir / "run.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "run_id": "run-20261208-000001",
                "phase": phase,
                "algorithm": algorithm,
                "model_variant": variant,
                "status": "completed",
            }
        )
    )
    return run_dir


def test_default_checkpoint_path_uses_latest_complete_run(
    monkeypatch,
    tmp_path,
):
    tabular_root = tmp_path / "tabular"
    dnn_root = tmp_path / "dnn"
    tabular_run = write_complete_run(
        tabular_root,
        "v4_dataset",
        "q_learning",
    )
    dnn_run = write_complete_run(
        dnn_root,
        "v4_dataset",
        "dqn",
    )
    monkeypatch.setattr(
        "scripts.evaluate.DEFAULT_TABULAR_OUTPUT_ROOT",
        tabular_root,
    )
    monkeypatch.setattr(
        "scripts.evaluate.DEFAULT_EXPERIMENT_OUTPUT_ROOT",
        dnn_root,
    )

    assert default_checkpoint_path("q_learning") == (
        tabular_run / "checkpoint.pkl"
    )
    assert default_checkpoint_path("dqn") == (
        dnn_run / "best_checkpoint.pt"
    )


def test_default_checkpoint_path_uses_shared_neural_directory(
    monkeypatch,
    tmp_path,
):
    checkpoint_path = write_complete_run(
        tmp_path,
        "v4_dataset",
        "ppo",
    ) / "best_checkpoint.pt"
    monkeypatch.setattr(
        "scripts.evaluate.DEFAULT_EXPERIMENT_OUTPUT_ROOT",
        tmp_path,
    )

    assert default_checkpoint_path("ppo") == checkpoint_path


def test_default_checkpoint_path_uses_canonical_run_directory(
    monkeypatch,
    tmp_path,
):
    baseline_path = write_complete_run(
        tmp_path,
        "v4_dataset",
        "ppo",
    ) / "best_checkpoint.pt"
    monkeypatch.setattr(
        "scripts.evaluate.DEFAULT_EXPERIMENT_OUTPUT_ROOT",
        tmp_path,
    )

    assert default_checkpoint_path("ppo") == baseline_path


def test_evaluation_reads_network_configuration_from_checkpoint(
    tmp_path,
):
    checkpoint_path = tmp_path / "checkpoint.pt"
    torch.save(
        {
            "network_architecture": "residual",
            "residual_layers": 4,
        },
        checkpoint_path,
    )

    assert checkpoint_network_configuration(
        "ppo",
        checkpoint_path,
        torch.device("cpu"),
    ) == ("residual", 4)


def test_evaluate_rollout_animation_defaults(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "sys.argv",
        [
            "evaluate.py",
            "--algo",
            "q_learning",
            "--dataset",
            "data/datasets/dataset_200x50x50_t5_seed42/validation.npz",
            "--checkpoint",
            str(tmp_path / "checkpoint.pkl"),
        ],
    )

    args = parse_evaluate_args()

    assert args.checkpoint == tmp_path / "checkpoint.pkl"
    assert args.dataset_label == "val"
    assert args.no_rollout_animations
    assert args.no_q_plots
    assert args.no_plot
    assert args.rollout_animation_fps == 8.0
    assert args.rollout_animation_output_dir is None
    assert default_rollout_animation_output_dir(
        args.checkpoint
    ) == tmp_path / "rollout_animations"


def test_evaluate_rollout_animation_cli_overrides(monkeypatch, tmp_path):
    output_dir = tmp_path / "animations"

    monkeypatch.setattr(
        "sys.argv",
        [
            "evaluate.py",
            "--algo",
            "dqn",
            "--dataset",
            "data/datasets/dataset_200x50x50_t5_seed42/same_layout_new_goals.npz",
            "--checkpoint",
            str(tmp_path / "checkpoint.pt"),
            "--dataset-label",
            "heldout_goals",
            "--rollout-animation-output-dir",
            str(output_dir),
            "--rollout-animation-fps",
            "12",
            "--no-rollout-animations",
        ],
    )

    args = parse_evaluate_args()

    assert args.dataset_label == "heldout_goals"
    assert args.rollout_animation_output_dir == output_dir
    assert args.rollout_animation_fps == 12.0
    assert args.no_rollout_animations


def test_evaluate_visual_outputs_can_be_enabled(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "sys.argv",
        [
            "evaluate.py",
            "--algo",
            "ppo",
            "--dataset",
            "data/datasets/dataset_200x50x50_t5_seed42/validation.npz",
            "--checkpoint",
            str(tmp_path / "checkpoint.pt"),
            "--plot",
            "--q-plots",
            "--rollout-animations",
        ],
    )

    args = parse_evaluate_args()

    assert not args.no_plot
    assert not args.no_q_plots
    assert not args.no_rollout_animations


def test_evaluate_accepts_legacy_sampling_flags(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "sys.argv",
        [
            "evaluate.py",
            "--algo",
            "a2c",
            "--dataset",
            "data/datasets/dataset_200x50x50_t5_seed42/test.npz",
            "--checkpoint",
            str(tmp_path / "checkpoint.pt"),
            "--episodes",
            "7",
            "--fixed-index",
            "2",
        ],
    )

    args = parse_evaluate_args()

    assert args.episodes == 7
    assert args.fixed_index == 2
    assert not args.all_tasks


def test_evaluate_accepts_legacy_all_tasks_flag(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "sys.argv",
        [
            "evaluate.py",
            "--algo",
            "a2c",
            "--dataset",
            "data/datasets/dataset_200x50x50_t5_seed42/test.npz",
            "--checkpoint",
            str(tmp_path / "checkpoint.pt"),
            "--all-tasks",
        ],
    )

    args = parse_evaluate_args()

    assert args.all_tasks
    assert args.episodes is None
    assert args.fixed_index is None


def test_evaluate_rejects_all_tasks_with_fixed_index(
    monkeypatch,
):
    monkeypatch.setattr(
        "sys.argv",
        [
            "evaluate.py",
            "--algo",
            "a2c",
            "--all-tasks",
            "--fixed-index",
            "1",
        ],
    )

    with pytest.raises(SystemExit):
        parse_evaluate_args()


def test_evaluation_episode_plan_defaults_to_every_task_once():
    env = SimpleNamespace(num_tasks=4)

    episode_count, task_indices = evaluation_episode_plan(
        env,
        episodes=None,
        fixed_index=None,
        all_tasks=False,
    )

    assert episode_count == 4
    assert task_indices == [0, 1, 2, 3]


def test_evaluation_episode_plan_supports_legacy_sampling_modes():
    env = SimpleNamespace(num_tasks=4)

    assert evaluation_episode_plan(
        env,
        episodes=3,
        fixed_index=None,
        all_tasks=False,
    ) == (3, None)
    assert evaluation_episode_plan(
        env,
        episodes=3,
        fixed_index=2,
        all_tasks=False,
    ) == (3, [2, 2, 2])
    assert evaluation_episode_plan(
        env,
        episodes=None,
        fixed_index=2,
        all_tasks=False,
    ) == (200, [2] * 200)


def test_evaluate_rejects_nonpositive_episodes(monkeypatch):
    monkeypatch.setattr(
        "sys.argv",
        [
            "evaluate.py",
            "--algo",
            "a2c",
            "--episodes",
            "0",
        ],
    )

    with pytest.raises(SystemExit):
        parse_evaluate_args()


def test_best_trial_checkpoint_path_selects_algorithm_best(tmp_path):
    tuning_results_path = (
        tmp_path / "tuning_results.csv"
    )
    tuning_results_path.write_text(
        "trial,algorithm,objective,checkpoint_path\n"
        "1,a2c,0.3,runs/dnn/dataset_alpha/tuning/trials/trial_001/a2c/best_checkpoint.pt\n"
        "2,dqn,0.8,runs/dnn/dataset_alpha/tuning/trials/trial_002/dqn/best_checkpoint.pt\n"
        "3,a2c,0.5,runs/dnn/dataset_alpha/tuning/trials/trial_003/a2c/best_checkpoint.pt\n"
    )

    assert best_trial_checkpoint_path(
        "a2c",
        tuning_results_path,
    ) == Path(
        "runs/dnn/dataset_alpha/tuning/trials/trial_003/a2c/best_checkpoint.pt"
    )


def test_best_trial_checkpoint_path_rejects_missing_algorithm(tmp_path):
    tuning_results_path = (
        tmp_path / "tuning_results.csv"
    )
    tuning_results_path.write_text(
        "trial,algorithm,objective,checkpoint_path\n"
        "1,dqn,0.8,runs/dnn/dataset_alpha/tuning/trials/trial_001/dqn/best_checkpoint.pt\n"
    )

    with pytest.raises(
        ValueError,
        match="No tuning_results.csv rows",
    ):
        best_trial_checkpoint_path(
            "a2c",
            tuning_results_path,
        )


def test_evaluate_best_trial_uses_tuning_results_csv(
    monkeypatch,
    tmp_path,
):
    tuning_results_path = (
        tmp_path / "tuning_results.csv"
    )
    tuning_results_path.write_text(
        "trial,algorithm,objective,checkpoint_path\n"
        "1,a2c,0.2,runs/dnn/dataset_alpha/tuning/trials/trial_001/a2c/best_checkpoint.pt\n"
        "2,a2c,0.7,runs/dnn/dataset_alpha/tuning/trials/trial_002/a2c/best_checkpoint.pt\n"
    )

    monkeypatch.setattr(
        "sys.argv",
        [
            "evaluate.py",
            "--algo",
            "a2c",
            "--dataset",
            "data/datasets/dataset_200x50x50_t5_seed42/test.npz",
            "--best-trial",
            "--tuning-results",
            str(tuning_results_path),
        ],
    )

    args = parse_evaluate_args()

    assert args.best_trial
    assert args.tuning_results == tuning_results_path
    assert args.checkpoint == Path(
        "runs/dnn/dataset_alpha/tuning/trials/trial_002/a2c/best_checkpoint.pt"
    )


def test_evaluate_best_trial_rejects_explicit_checkpoint(
    monkeypatch,
):
    monkeypatch.setattr(
        "sys.argv",
        [
            "evaluate.py",
            "--algo",
            "a2c",
            "--dataset",
            "data/datasets/dataset_200x50x50_t5_seed42/test.npz",
            "--best-trial",
            "--checkpoint",
            "runs/dnn/training/a2c/checkpoint.pt",
        ],
    )

    with pytest.raises(SystemExit):
        parse_evaluate_args()


def test_default_tuning_results_path_uses_tuning_run_csv():
    assert default_tuning_results_path(
        Path(
            "data/datasets/dataset_200x50x50_t5_seed42/test.npz"
        )
    ) == Path(
        "runs/dnn/dataset_200x50x50_t5_seed42/tuning/"
        "tuning_results.csv"
    )


def test_infer_dataset_label_recognizes_validation_splits():
    assert infer_dataset_label(
        Path("data/datasets/dataset_200x50x50_t5_seed42/validation.npz")
    ) == "val"
    assert infer_dataset_label(
        Path("data/datasets/dataset_200x50x50_t5_seed42/same_layout_new_goals.npz")
    ) == "val-same"
    assert infer_dataset_label(
        Path("data/datasets/dataset_200x50x50_t5_seed42/test.npz")
    ) == "test"
    assert infer_dataset_label(
        Path("data/datasets/dataset_200x50x50_t5_seed42/validation_natural.npz")
    ) == "val-natural"
    assert infer_dataset_label(
        Path("data/datasets/dataset_200x50x50_t5_seed42/test_natural.npz")
    ) == "test-natural"


def test_same_layout_dataset_for_validation_sibling(tmp_path):
    validation_path = tmp_path / "validation.npz"
    same_layout_path = (
        tmp_path / "same_layout_new_goals.npz"
    )
    validation_path.write_bytes(b"")
    same_layout_path.write_bytes(b"")

    assert same_layout_dataset_for(
        validation_path
    ) == same_layout_path


def test_same_layout_dataset_for_non_validation_dataset(tmp_path):
    test_path = tmp_path / "test.npz"
    test_path.write_bytes(b"")

    assert same_layout_dataset_for(test_path) is None


def test_evaluation_csv_rows_strip_rollout_trace():
    rows = evaluation_csv_rows(
        [
            {
                "episode": 1,
                "task_index": 2,
                "rollout_trace": {
                    "positions": [
                        [0, 0],
                    ],
                },
            }
        ]
    )

    assert rows == [
        {
            "episode": 1,
            "task_index": 2,
        }
    ]


def test_dataset_split_aliases_name_layout_counts(monkeypatch):
    monkeypatch.setattr(
        "sys.argv",
        [
            "generate_dataset.py",
            "--train-mazes",
            "3",
            "--validation-mazes",
            "2",
            "--test-mazes",
            "1",
            "--tasks-per-maze",
            "4",
        ],
    )

    args = parse_dataset_args()

    assert args.train_mazes == 3
    assert args.validation_mazes == 2
    assert args.test_mazes == 1
    assert args.tasks_per_maze == 4


def test_legacy_dataset_split_flags_still_parse(monkeypatch):
    monkeypatch.setattr(
        "sys.argv",
        [
            "generate_dataset.py",
            "--train",
            "3",
            "--validation",
            "2",
            "--test",
            "1",
        ],
    )

    args = parse_dataset_args()

    assert args.train_mazes == 3
    assert args.validation_mazes == 2
    assert args.test_mazes == 1


def test_training_progress_messages_enabled_by_default(monkeypatch):
    monkeypatch.setattr(
        "sys.argv",
        [
            "train.py",
            "--algo",
            "dqn",
        ],
    )

    args = parse_train_args()

    assert args.no_progress is False


def test_training_uses_baseline_network_by_default(monkeypatch):
    monkeypatch.setattr(
        "sys.argv",
        [
            "train.py",
            "--algo",
            "ppo",
        ],
    )

    args = parse_train_args()

    assert args.network_architecture == "baseline"
    assert args.residual_layers == 2


def test_raw_neural_training_keeps_constructor_defaults(monkeypatch):
    monkeypatch.setattr(
        "sys.argv",
        [
            "train.py",
            "--algo",
            "ppo",
        ],
    )

    args = parse_train_args()

    assert args.best_config is None


def test_dataset_bundle_neural_training_uses_best_config_by_default():
    args = SimpleNamespace(
        algorithm="ppo",
        best_config=None,
        dataset_bundle_name="v3_dataset",
    )

    apply_default_best_config(args)

    assert args.best_config.name == (
        "__algorithm_default_best_config__"
    )


def test_tabular_training_does_not_use_best_config_by_default(
    monkeypatch,
):
    monkeypatch.setattr(
        "sys.argv",
        [
            "train.py",
            "--algo",
            "q_learning",
        ],
    )

    args = parse_train_args()

    assert args.best_config is None


def test_parse_train_args_accepts_initial_checkpoint(
    monkeypatch,
    tmp_path,
):
    checkpoint = tmp_path / "v3" / "best_checkpoint.pt"
    monkeypatch.setattr(
        "sys.argv",
        [
            "train.py",
            "--algo",
            "ppo",
            "--dataset",
            str(tmp_path / "v4.npz"),
            "--init-checkpoint",
            str(checkpoint),
        ],
    )

    args = parse_train_args()

    assert args.init_checkpoint == checkpoint
    assert "init_checkpoint" in args.resume_metadata_cli_fields


def test_resume_preserves_explicit_initial_checkpoint(
    tmp_path,
):
    checkpoint = tmp_path / "checkpoint.pt"
    args = SimpleNamespace(
        algorithm="ppo",
        init_checkpoint=checkpoint,
        resume_metadata_cli_fields={"init_checkpoint"},
    )
    metadata = {
        "algorithm": "ppo",
        "initial_checkpoint": str(checkpoint),
        "dataset": str(tmp_path / "train.npz"),
        "fixed_index": None,
        "max_steps": 20,
        "seed": 42,
        "rollouts_per_task": 10,
        "task_batch_size": 1,
        "rollout_group_size": 1,
        "network_architecture": "baseline",
        "residual_layers": 2,
        "validation_dataset": None,
        "same_layout_dataset": None,
        "natural_validation_dataset": None,
        "train_greedy": True,
        "validation_episodes": 1,
        "validation_all_tasks": False,
        "early_stopping_patience": None,
        "early_stopping_min_delta": 0.0,
    }

    apply_resume_training_state_defaults(args, metadata)

    assert args.init_checkpoint == checkpoint


def test_training_state_metadata_rejects_different_initial_checkpoint(
    tmp_path,
):
    args = SimpleNamespace(
        algorithm="ppo",
        dataset=tmp_path / "train.npz",
        init_checkpoint=tmp_path / "used-checkpoint.pt",
        fixed_index=None,
        max_steps=20,
        seed=42,
        rollouts_per_task=10,
        validation_dataset=tmp_path / "validation.npz",
        same_layout_dataset=None,
        validation_episodes=1,
        validation_all_tasks=False,
        early_stopping_patience=None,
        early_stopping_min_delta=0.0,
    )
    metadata = training_state_metadata(
        args=args,
        agent_hyperparameters={"learning_rate": 0.001},
        task_selection_pass_budget=10,
        task_batch_size=1,
        rollout_group_size=1,
    )
    args.init_checkpoint = tmp_path / "different-checkpoint.pt"
    requested_metadata = training_state_metadata(
        args=args,
        agent_hyperparameters={"learning_rate": 0.001},
        task_selection_pass_budget=10,
        task_batch_size=1,
        rollout_group_size=1,
    )

    with pytest.raises(
        RuntimeError,
        match="initial_checkpoint",
    ):
        validate_training_state_metadata(
            {"metadata": metadata},
            requested_metadata,
        )


def test_initial_checkpoint_configuration_uses_checkpoint_encoder(
    tmp_path,
):
    args = SimpleNamespace(
        algorithm="ppo",
        network_architecture="baseline",
        residual_layers=2,
        resume_metadata_cli_fields=set(),
    )
    checkpoint = {
        "algorithm": "ppo",
        "network_architecture": "residual",
        "residual_layers": 4,
        "hyperparameters": {
            "feature_dim": 96,
            "kernel_size": 5,
        },
    }

    encoder = configure_initial_checkpoint(args, checkpoint)

    assert args.network_architecture == "residual"
    assert args.residual_layers == 4
    assert encoder["feature_dim"] == 96
    assert encoder["kernel_size"] == 5


def test_initial_checkpoint_loads_weights_and_syncs_dqn_target(
    tmp_path,
):
    source = torch.nn.Linear(3, 2)
    target_online = torch.nn.Linear(3, 2)
    target_network = torch.nn.Linear(3, 2)
    checkpoint_path = tmp_path / "checkpoint.pt"
    torch.save(
        {
            "algorithm": "dqn",
            "model_state_dict": source.state_dict(),
        },
        checkpoint_path,
    )

    checkpoint = load_neural_checkpoint_payload(
        checkpoint_path,
        torch.device("cpu"),
    )
    agent = SimpleNamespace(
        online_network=target_online,
        target_network=target_network,
    )

    load_initial_checkpoint_into_agent(
        "dqn",
        agent,
        checkpoint,
        checkpoint_path,
    )

    for key, value in source.state_dict().items():
        torch.testing.assert_close(
            agent.online_network.state_dict()[key],
            value,
        )
        torch.testing.assert_close(
            agent.target_network.state_dict()[key],
            value,
        )


def test_initial_checkpoint_refreshes_entropy_coefficient(
    tmp_path,
):
    source = torch.nn.Linear(3, 2)
    target = torch.nn.Linear(3, 2)
    checkpoint_path = tmp_path / "checkpoint.pt"
    torch.save(
        {
            "algorithm": "a2c",
            "model_state_dict": source.state_dict(),
            "entropy_coefficient": 0.004,
        },
        checkpoint_path,
    )

    checkpoint = load_neural_checkpoint_payload(
        checkpoint_path,
        torch.device("cpu"),
    )
    agent = SimpleNamespace(
        network=target,
        entropy_coefficient=0.18,
    )

    load_initial_checkpoint_into_agent(
        "a2c",
        agent,
        checkpoint,
        checkpoint_path,
    )

    assert agent.entropy_coefficient == 0.18


def test_best_checkpoint_saves_dynamic_entropy_coefficient(
    tmp_path,
):
    checkpoint_path = tmp_path / "best_checkpoint.pt"
    save_neural_checkpoint_state(
        checkpoint_path,
        "a2c",
        {"weight": torch.ones(1)},
        entropy_coefficient=0.004,
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    assert checkpoint["entropy_coefficient"] == 0.004


def test_initial_checkpoint_rejects_incompatible_weights(tmp_path):
    checkpoint_path = tmp_path / "checkpoint.pt"
    source = torch.nn.Linear(3, 2)
    torch.save(
        {
            "algorithm": "ppo",
            "model_state_dict": source.state_dict(),
        },
        checkpoint_path,
    )
    checkpoint = load_neural_checkpoint_payload(
        checkpoint_path,
        torch.device("cpu"),
    )
    agent = SimpleNamespace(
        network=torch.nn.Linear(4, 2),
    )

    with pytest.raises(
        RuntimeError,
        match="compatible maze dimensions",
    ):
        load_initial_checkpoint_into_agent(
            "ppo",
            agent,
            checkpoint,
            checkpoint_path,
        )


def test_training_accepts_residual_network_configuration(
    monkeypatch,
):
    monkeypatch.setattr(
        "sys.argv",
        [
            "train.py",
            "--algo",
            "ppo",
            "--network-architecture",
            "residual",
            "--residual-layers",
            "4",
        ],
    )

    args = parse_train_args()

    assert args.network_architecture == "residual"
    assert args.residual_layers == 4


def test_training_plots_disabled_by_default(monkeypatch):
    monkeypatch.setattr(
        "sys.argv",
        [
            "train.py",
            "--algo",
            "dqn",
        ],
    )

    args = parse_train_args()

    assert args.no_plot is True


def test_training_accepts_plot_opt_in(monkeypatch):
    monkeypatch.setattr(
        "sys.argv",
        [
            "train.py",
            "--algo",
            "dqn",
            "--plot",
        ],
    )

    args = parse_train_args()

    assert args.no_plot is False


def test_training_accepts_no_plot(monkeypatch):
    monkeypatch.setattr(
        "sys.argv",
        [
            "train.py",
            "--algo",
            "dqn",
            "--no-plot",
        ],
    )

    args = parse_train_args()

    assert args.no_plot is True


def test_training_tensorboard_disabled_by_default(monkeypatch):
    monkeypatch.setattr(
        "sys.argv",
        [
            "train.py",
            "--algo",
            "dqn",
        ],
    )

    args = parse_train_args()

    assert args.tensorboard is False


def test_training_matches_tuning_early_stopping_defaults(monkeypatch):
    monkeypatch.setattr(
        "sys.argv",
        [
            "train.py",
            "--algo",
            "dqn",
        ],
    )

    args = parse_train_args()

    assert args.validation_all_tasks is True
    assert args.train_greedy is False
    assert args.early_stopping_patience == 35
    assert args.early_stopping_min_delta == 0.0


def test_training_accepts_train_greedy_opt_in(monkeypatch):
    monkeypatch.setattr(
        "sys.argv",
        [
            "train.py",
            "--algo",
            "dqn",
            "--train-greedy",
        ],
    )

    args = parse_train_args()

    assert args.train_greedy is True


def test_training_accepts_no_natural_validation_dataset(monkeypatch):
    monkeypatch.setattr(
        "sys.argv",
        [
            "train.py",
            "--algo",
            "ppo",
            "--no-natural-validation-dataset",
        ],
    )

    args = parse_train_args()

    assert args.natural_validation_dataset is None
    assert args.disable_natural_validation_dataset is True


def test_training_accepts_no_progress(monkeypatch):
    monkeypatch.setattr(
        "sys.argv",
        [
            "train.py",
            "--algo",
            "dqn",
            "--no-progress",
        ],
    )

    args = parse_train_args()

    assert args.no_progress is True


def test_training_resume_restores_training_state(
    monkeypatch,
):
    monkeypatch.setattr(
        "sys.argv",
        [
            "train.py",
            "--algo",
            "dqn",
            "--resume",
        ],
    )

    args = parse_train_args()

    assert args.resume is True


def test_training_rejects_removed_resume_training_state_flag(
    monkeypatch,
):
    monkeypatch.setattr(
        "sys.argv",
        [
            "train.py",
            "--algo",
            "dqn",
            "--resume-training-state",
        ],
    )

    with pytest.raises(SystemExit):
        parse_train_args()


def test_training_rejects_removed_validation_interval_flag(
    monkeypatch,
):
    monkeypatch.setattr(
        "sys.argv",
        [
            "train.py",
            "--algo",
            "dqn",
            "--validation-interval",
            "5",
        ],
    )

    with pytest.raises(SystemExit):
        parse_train_args()


def test_create_run_directory_uses_readable_unique_name(tmp_path):
    run_dir = create_run_directory(
        tmp_path / "ppo" / "cnn-baseline",
        run_name="Fresh GRU idea",
        now=datetime(2026, 12, 8, 1, 2, 3),
        token="abc12345",
    )

    assert run_dir == (
        tmp_path
        / "ppo"
        / "cnn-baseline"
        / "run-20261208-010203-abc12345__fresh-gru-idea"
    )


def test_model_variant_name_keeps_architecture_variants_separate():
    assert model_variant_name(
        "ppo",
        "baseline",
        2,
    ) == "cnn-baseline"
    assert model_variant_name(
        "ppo",
        "residual",
        3,
    ) == "cnn-residual-l3"
    assert model_variant_name(
        "q_learning",
        "baseline",
        2,
    ) == "tabular"


def test_run_parent_directory_includes_phase_algorithm_and_variant():
    assert run_parent_directory(
        runs_root=Path("runs/dnn"),
        dataset_name="v4_dataset",
        phase=FINETUNING_PHASE,
        algorithm="ppo",
        model_variant="cnn-baseline",
    ) == Path(
        "runs/dnn/v4_dataset/finetuning/ppo/cnn-baseline"
    )


def test_run_manifest_round_trips(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    manifest = {
        "schema_version": 1,
        "run_id": "run-001",
        "phase": TRAINING_PHASE,
    }

    write_run_manifest(run_dir, manifest)

    assert load_run_manifest(run_dir) == manifest


def test_fresh_run_allocates_a_new_directory(tmp_path):
    args = SimpleNamespace(
        resume=False,
        overwrite=False,
        run_dir=None,
        run_name="baseline",
        experiment_root=tmp_path / "runs",
        experiment_name="dataset",
        dataset=tmp_path / "dataset" / "train.npz",
        algorithm="ppo",
        network_architecture="baseline",
        residual_layers=2,
    )
    args.dataset.parent.mkdir()
    (args.dataset.parent / "metadata.json").write_text(
        json.dumps(
            {
                "train_mazes": 2000,
                "validation_mazes": 200,
                "test_mazes": 200,
                "tasks_per_maze": 5,
                "master_seed": 42,
            }
        )
    )

    run_dir = resolve_training_run_directory(
        args,
        phase=TRAINING_PHASE,
    )

    assert run_dir.parent == (
        tmp_path
        / "runs"
        / "v1_dataset_2000x200x200_t5_seed42"
        / "training"
        / "ppo"
        / "cnn-baseline"
    )
    assert run_dir.name.endswith("__baseline")
    assert run_dir.is_dir()


def test_existing_run_requires_explicit_resume_or_overwrite(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    args = SimpleNamespace(
        resume=False,
        overwrite=False,
        run_dir=run_dir,
    )

    with pytest.raises(RuntimeError, match="already exists"):
        resolve_training_run_directory(
            args,
            phase=TRAINING_PHASE,
        )


def test_overwrite_removes_known_artifacts_without_prompt(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    for path in training_output_paths(run_dir, "ppo"):
        path.write_text("old")

    args = SimpleNamespace(
        resume=False,
        overwrite=True,
        run_dir=run_dir,
        algorithm="ppo",
    )

    resolved = resolve_training_run_directory(
        args,
        phase=TRAINING_PHASE,
    )

    assert resolved == run_dir
    assert list(run_dir.iterdir()) == []


def test_resume_training_state_defaults_to_stored_metadata(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(
        "sys.argv",
        [
            "train.py",
            "--algo",
            "ppo",
            "--resume",
            "--rollouts-per-task",
            "300",
        ],
    )

    args = parse_train_args()
    metadata = {
        "algorithm": "ppo",
        "agent_hyperparameters": {
            "learning_rate": 0.0001,
        },
        "dataset": str(tmp_path / "train.npz"),
        "fixed_index": None,
        "max_steps": 80,
        "seed": 123,
        "rollouts_per_task": 1000,
        "task_selection_pass_budget": 1000,
        "task_batch_size": 32,
        "rollout_group_size": 1,
        "validation_dataset": str(
            tmp_path / "validation.npz"
        ),
        "same_layout_dataset": None,
        "validation_interval": 5,
        "validation_episodes": 17,
        "validation_all_tasks": False,
        "early_stopping_patience": 9,
        "early_stopping_min_delta": 0.01,
    }

    apply_resume_training_state_defaults(
        args,
        metadata,
    )

    assert args.dataset == tmp_path / "train.npz"
    assert args.max_steps == 80
    assert args.seed == 123
    assert args.rollouts_per_task == 300
    assert args.task_batch_size == 32
    assert args.validation_dataset == tmp_path / "validation.npz"
    assert args.validation_all_tasks is False
    assert args.early_stopping_patience == 9
    assert args.early_stopping_min_delta == 0.01
    assert resume_training_state_allowed_mismatches(
        args
    ) == {
        "rollouts_per_task",
        "task_selection_pass_budget",
    }


def test_training_accepts_retroactive_early_stop(
    monkeypatch,
):
    monkeypatch.setattr(
        "sys.argv",
        [
            "train.py",
            "--algo",
            "ppo",
            "--resume",
            "--retroactive-early-stop",
        ],
    )

    args = parse_train_args()

    assert args.retroactive_early_stop is True


def test_validation_progress_formats_best_in_parentheses():
    assert (
        format_validation_progress_message(
            "validation",
            dataset_epoch=103,
            task_selection_pass_budget=200,
            validation_score=0.419,
            success_rate=0.625,
            best_score=0.439,
        )
        == "                        val          eff=0.419 "
        "succ=0.625 (best=0.439)"
    )


def test_validation_progress_formats_early_stopping_status():
    assert (
        format_validation_progress_message(
            "validation",
            dataset_epoch=103,
            task_selection_pass_budget=200,
            validation_score=0.419,
            success_rate=0.625,
            best_score=0.439,
            early_stopping_counter=2,
            early_stopping_patience=3,
        )
        == "                        val          eff=0.419 "
        "succ=0.625 es=2/3 (best=0.439)"
    )


def test_validation_progress_can_include_pass_prefix():
    assert (
        format_validation_progress_message(
            "validation",
            dataset_epoch=3,
            task_selection_pass_budget=1000,
            validation_score=0.483,
            success_rate=0.491,
            best_score=0.483,
            early_stopping_counter=0,
            early_stopping_patience=35,
            include_pass_prefix=True,
        )
        == "pass    3/1000 [0.3%] | val          eff=0.483 "
        "succ=0.491 es=0/35 (best=0.483)"
    )


def test_validation_progress_formats_train_greedy_label():
    assert (
        format_validation_progress_message(
            "train_greedy",
            dataset_epoch=5,
            task_selection_pass_budget=1000,
            validation_score=0.512,
            success_rate=0.6,
        )
        == "                        train-greedy eff=0.512 "
        "succ=0.600"
    )


def test_initialization_progress_formats_validation_label():
    assert (
        format_initialization_progress_message(
            "initial_validation",
            {
                "mean_path_efficiency": 0.001,
                "success_rate": 0.001,
            },
        )
        == "init                  | val          eff=0.001 succ=0.001"
    )


def test_validation_progress_formats_natural_validation_label():
    assert (
        format_validation_progress_message(
            "natural_validation",
            dataset_epoch=5,
            task_selection_pass_budget=1000,
            validation_score=0.512,
            success_rate=0.6,
        )
        == "                        val-natural  eff=0.512 "
        "succ=0.600"
    )


def test_task_selection_pass_progress_formats_task_counter():
    assert (
        format_task_selection_pass_task_progress_message(
            dataset_epoch=63,
            task_selection_pass_budget=1000,
            completed_tasks=7,
            total_tasks=35,
        )
        == "pass   63/1000 [6.3%] | task 7/35 [20.0%]"
    )


def test_task_selection_pass_progress_aligns_short_budgets():
    message = format_task_selection_pass_task_progress_message(
        dataset_epoch=1,
        task_selection_pass_budget=63,
        completed_tasks=7,
        total_tasks=35,
    )

    assert message == (
        "pass  1/63 [1.6%]     | task 7/35 [20.0%]"
    )


def test_training_epoch_progress_includes_success_and_efficiency():
    assert (
        format_training_epoch_progress_message(
            dataset_epoch=2,
            task_selection_pass_budget=4,
            epoch_metrics=[
                make_metrics(
                    episode=1,
                    epoch=2,
                ),
                make_metrics(
                    episode=2,
                    epoch=2,
                ),
            ],
        )
            == "pass 2/4 [50.0%]      | task 1/1 [100.0%]\n"
            "                        train        eff=0.714 "
        "succ=1.000 steps=7.0"
    )


def test_training_epoch_progress_formats_epoch_summary():
    assert (
        format_training_epoch_progress_message(
            dataset_epoch=5,
            task_selection_pass_budget=1000,
            epoch_metrics=[
                EpisodeMetrics(
                    episode=1,
                    epoch=5,
                    task_index=0,
                    layout_index=0,
                    episode_return=-1.0,
                    steps=12,
                    internal_updates=1,
                    success=True,
                    wall_collisions=0,
                    optimal_path_length=10,
                    path_efficiency=0.8,
                ),
                EpisodeMetrics(
                    episode=2,
                    epoch=5,
                    task_index=1,
                    layout_index=0,
                    episode_return=-3.0,
                    steps=20,
                    internal_updates=1,
                    success=False,
                    wall_collisions=2,
                    optimal_path_length=10,
                    path_efficiency=0.0,
                ),
            ],
        )
        == "pass    5/1000 [0.5%] | task 2/2 [100.0%]\n"
        "                        train        eff=0.400 "
        "succ=0.500 steps=16.0"
    )


def test_same_layout_dataset_matches_validation_size(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "sys.argv",
        [
            "generate_dataset.py",
            "--train-mazes",
            "3",
            "--validation-mazes",
            "3",
            "--test-mazes",
            "1",
            "--tasks-per-maze",
            "1",
            "--height",
            "5",
            "--width",
            "5",
            "--min-path-length",
            "2",
            "--output-dir",
            str(tmp_path),
        ],
    )

    generate_dataset_main()

    with np.load(
        tmp_path / "train.npz"
    ) as train_data, np.load(
        tmp_path / "train_tune.npz"
    ) as train_tune_data, np.load(
        tmp_path / "validation.npz"
    ) as validation_data, np.load(
        tmp_path / "same_layout_new_goals.npz"
    ) as same_layout_data, np.load(
        tmp_path / "validation_tune.npz"
    ) as validation_tune_data:
        assert validation_data[
            "layouts"
        ].shape == same_layout_data[
            "layouts"
        ].shape
        assert len(
            validation_data["starts"]
        ) == len(
            same_layout_data["starts"]
        )
        assert len(train_tune_data["layouts"]) == 3
        assert len(validation_tune_data["layouts"]) == 3
        assert set(train_tune_data["seeds"]).issubset(
            set(train_data["seeds"])
        )


def test_generate_dataset_experiment_name_does_not_change_output_dir(
    monkeypatch,
):
    monkeypatch.setattr(
        "sys.argv",
        [
            "generate_dataset.py",
            "--train",
            "7",
            "--validation",
            "3",
            "--test",
            "2",
            "--tasks-per-maze",
            "4",
            "--seed",
            "99",
            "--experiment-name",
            "Generalization Followup",
        ],
    )

    args = parse_dataset_args()

    assert args.output_dir == Path(
        "data/datasets/dataset_7x3x2_t4_seed99"
    )


def test_generate_dataset_default_output_dir_is_derived(
    monkeypatch,
):
    monkeypatch.setattr(
        "sys.argv",
        [
            "generate_dataset.py",
            "--train",
            "7",
            "--validation",
            "3",
            "--test",
            "2",
            "--tasks-per-maze",
            "4",
            "--seed",
            "99",
        ],
    )

    args = parse_dataset_args()

    assert args.output_dir == Path(
        "data/datasets/dataset_7x3x2_t4_seed99"
    )


def test_generate_dataset_explicit_output_dir_wins(
    monkeypatch,
    tmp_path,
):
    output_dir = tmp_path / "custom"
    monkeypatch.setattr(
        "sys.argv",
        [
            "generate_dataset.py",
            "--experiment-name",
            "ignored",
            "--output-dir",
            str(output_dir),
        ],
    )

    args = parse_dataset_args()

    assert args.output_dir == output_dir


def test_tuning_layout_counts_are_fixed_and_capped():
    assert tuning_layout_count(5000, 100) == 100
    assert tuning_layout_count(500, 40) == 40
    assert tuning_layout_count(50, 100) == 50


def test_neural_hyperparameters_filter_unset_values():
    args = SimpleNamespace(
        batch_size=32,
        clip_epsilon=None,
        entropy_coefficient=None,
        entropy_coefficient_decay=None,
        entropy_coefficient_min=None,
        epsilon_decay=None,
        epsilon_min=None,
        epsilon_start=None,
        gae_lambda=None,
        gamma=0.97,
        learning_rate=0.0001,
        min_replay_size=None,
        minibatch_size=None,
        replay_capacity=None,
        target_update_interval=None,
        train_frequency=None,
        update_epochs=None,
        value_coefficient=None,
    )

    assert neural_hyperparameters_from_args(
        args
    ) == {
        "batch_size": 32,
        "gamma": 0.97,
        "learning_rate": 0.0001,
    }


def test_parse_train_args_accepts_best_config_shorthand(
    monkeypatch,
    tmp_path,
):
    dataset_dir = tmp_path / "training_bundle"
    dataset_dir.mkdir()
    (dataset_dir / "train.npz").write_bytes(b"")
    (dataset_dir / "validation.npz").write_bytes(b"")
    (dataset_dir / "same_layout_new_goals.npz").write_bytes(b"")

    monkeypatch.setattr(
        "sys.argv",
        [
            "train.py",
            "--algo",
            "ppo",
            "--dataset",
            str(dataset_dir),
            "--best-config",
        ],
    )

    args = parse_train_args()
    resolve_dataset_bundle_args(args)

    if args.best_config.name == "__algorithm_default_best_config__":
        from scripts.train import default_best_config_path

        args.best_config = default_best_config_path(
            args.algorithm,
            dataset_name=args.dataset_bundle_name,
        )

    assert args.best_config == Path(
        "runs/dnn/training_bundle/tuning/best_config_ppo.json"
    )


def test_resolve_best_config_path_uses_bare_tuning_name():
    assert resolve_best_config_path(
        Path("dataset_200x50x50_t5_seed42"),
        "dqn",
    ) == Path(
        "runs/dnn/dataset_200x50x50_t5_seed42/tuning/best_config_dqn.json"
    )


def test_resolve_best_config_path_uses_tuning_directory(
    tmp_path,
):
    tuning_dir = tmp_path / "dataset_200x50x50_t5_seed42"
    tuning_dir.mkdir()

    assert resolve_best_config_path(
        tuning_dir,
        "dqn",
    ) == tuning_dir / "best_config_dqn.json"


def test_resolve_best_config_path_keeps_explicit_json_file():
    assert resolve_best_config_path(
        Path("configs/dqn_best.json"),
        "dqn",
    ) == Path("configs/dqn_best.json")


def test_parse_train_args_defaults_to_new_run_allocation(
    monkeypatch,
):
    monkeypatch.setattr(
        "sys.argv",
        [
            "train.py",
            "--algo",
            "ppo",
        ],
    )

    args = parse_train_args()

    assert args.run_dir is None
    assert args.run_name is None
    assert args.resume is False
    assert args.overwrite is False


def test_parse_train_args_accepts_explicit_run_actions(
    monkeypatch,
    tmp_path,
):
    run_dir = tmp_path / "run"
    monkeypatch.setattr(
        "sys.argv",
        [
            "train.py",
            "--algo",
            "ppo",
            "--run-dir",
            str(run_dir),
            "--run-name",
            "gru-fresh",
            "--overwrite",
        ],
    )

    args = parse_train_args()

    assert args.run_dir == run_dir
    assert args.run_name == "gru-fresh"
    assert args.overwrite is True


def test_resolve_dataset_bundle_args_infers_splits(
    tmp_path,
):
    dataset_dir = tmp_path / "v2_dataset_5000x500x500_t5_seed42"
    dataset_dir.mkdir()
    train_path = dataset_dir / "train.npz"
    validation_path = dataset_dir / "validation.npz"
    same_layout_path = dataset_dir / "same_layout_new_goals.npz"
    natural_validation_path = dataset_dir / "validation_natural.npz"

    train_path.write_bytes(b"train")
    validation_path.write_bytes(b"validation")
    same_layout_path.write_bytes(b"same-layout")
    natural_validation_path.write_bytes(b"natural-validation")

    args = SimpleNamespace(
        algorithm="ppo",
        dataset=dataset_dir,
        validation_dataset=None,
        same_layout_dataset=None,
        experiment_name=None,
        experiment_root=tmp_path / "runs",
    )

    resolve_dataset_bundle_args(args)

    assert args.dataset == train_path
    assert args.validation_dataset == validation_path
    assert args.same_layout_dataset == same_layout_path
    assert args.natural_validation_dataset == natural_validation_path
    assert args.dataset_bundle_name == (
        "v2_dataset_5000x500x500_t5_seed42"
    )


def test_resolve_dataset_bundle_args_allows_missing_same_layout_split(
    tmp_path,
):
    dataset_dir = tmp_path / "v4_dataset"
    dataset_dir.mkdir()
    train_path = dataset_dir / "train.npz"
    validation_path = dataset_dir / "validation.npz"
    train_path.write_bytes(b"train")
    validation_path.write_bytes(b"validation")

    args = SimpleNamespace(
        algorithm="ppo",
        dataset=dataset_dir,
        validation_dataset=None,
        same_layout_dataset=None,
        experiment_name=None,
        experiment_root=tmp_path / "runs",
    )

    resolve_dataset_bundle_args(args)

    assert args.dataset == train_path
    assert args.validation_dataset == validation_path
    assert args.same_layout_dataset is None


def test_resolve_dataset_bundle_args_can_disable_found_same_layout_split(
    tmp_path,
):
    dataset_dir = tmp_path / "dataset_bundle"
    dataset_dir.mkdir()
    for name in (
        "train.npz",
        "validation.npz",
        "same_layout_new_goals.npz",
    ):
        (dataset_dir / name).write_bytes(name.encode())

    args = SimpleNamespace(
        algorithm="ppo",
        dataset=dataset_dir,
        validation_dataset=None,
        same_layout_dataset=None,
        disable_same_layout_dataset=True,
        experiment_name=None,
        experiment_root=tmp_path / "runs",
    )

    resolve_dataset_bundle_args(args)

    assert args.same_layout_dataset is None


def test_resolve_dataset_bundle_args_can_disable_natural_validation(
    tmp_path,
):
    dataset_dir = tmp_path / "v2_dataset_5000x500x500_t5_seed42"
    dataset_dir.mkdir()
    for name in (
        "train.npz",
        "validation.npz",
        "same_layout_new_goals.npz",
        "validation_natural.npz",
    ):
        (dataset_dir / name).write_bytes(name.encode())

    args = SimpleNamespace(
        algorithm="ppo",
        dataset=dataset_dir,
        validation_dataset=None,
        same_layout_dataset=None,
        natural_validation_dataset=None,
        disable_natural_validation_dataset=True,
        output_dir=None,
        experiment_name=None,
        experiment_root=tmp_path / "runs",
    )

    resolve_dataset_bundle_args(args)

    assert args.natural_validation_dataset is None


def test_train_dataset_bundle_dir_for_reference_expands_dataset_name():
    assert dataset_bundle_dir_for_reference(
        Path("v2_dataset_5000x500x500_t5_seed42")
    ) == (
        Path("data")
        / "datasets"
        / "v2_dataset_5000x500x500_t5_seed42"
    )


def test_train_dataset_bundle_dir_for_reference_preserves_paths(
    tmp_path,
):
    explicit_relative = Path("data/datasets/dataset_200x50x50_t5_seed42/train.npz")
    explicit_absolute = tmp_path / "train.npz"

    assert (
        dataset_bundle_dir_for_reference(explicit_relative)
        == explicit_relative
    )
    assert (
        dataset_bundle_dir_for_reference(explicit_absolute)
        == explicit_absolute
    )


def test_resolve_dataset_bundle_args_accepts_dataset_name(
    tmp_path,
    monkeypatch,
):
    monkeypatch.chdir(tmp_path)
    dataset_dir = (
        tmp_path
        / "data"
        / "datasets"
        / "v2_dataset_5000x500x500_t5_seed42"
    )
    dataset_dir.mkdir(
        parents=True,
    )
    train_path = dataset_dir / "train.npz"
    validation_path = dataset_dir / "validation.npz"
    same_layout_path = dataset_dir / "same_layout_new_goals.npz"

    train_path.write_bytes(b"train")
    validation_path.write_bytes(b"validation")
    same_layout_path.write_bytes(b"same-layout")

    args = SimpleNamespace(
        algorithm="ppo",
        dataset=Path("v2_dataset_5000x500x500_t5_seed42"),
        validation_dataset=None,
        same_layout_dataset=None,
        output_dir=None,
        experiment_name=None,
        experiment_root=tmp_path / "runs",
    )

    resolve_dataset_bundle_args(args)

    assert args.dataset == train_path.relative_to(tmp_path)
    assert args.validation_dataset == validation_path.relative_to(
        tmp_path
    )
    assert args.same_layout_dataset == same_layout_path.relative_to(
        tmp_path
    )
    assert args.dataset_bundle_name == (
        "v2_dataset_5000x500x500_t5_seed42"
    )


def test_resolve_dataset_bundle_args_preserves_explicit_paths(
    tmp_path,
):
    dataset_dir = tmp_path / "dataset_bundle"
    dataset_dir.mkdir()
    (dataset_dir / "train.npz").write_bytes(b"train")
    (dataset_dir / "validation.npz").write_bytes(b"validation")
    (dataset_dir / "same_layout_new_goals.npz").write_bytes(
        b"same-layout"
    )
    explicit_validation = tmp_path / "custom_validation.npz"
    explicit_same_layout = tmp_path / "custom_same_layout.npz"
    args = SimpleNamespace(
        algorithm="dqn",
        dataset=dataset_dir,
        validation_dataset=explicit_validation,
        same_layout_dataset=explicit_same_layout,
        experiment_name=None,
        experiment_root=tmp_path / "runs",
    )

    resolve_dataset_bundle_args(args)

    assert args.dataset == dataset_dir / "train.npz"
    assert args.validation_dataset == explicit_validation
    assert args.same_layout_dataset == explicit_same_layout


def test_resolve_dataset_bundle_args_sets_bundle_name(tmp_path):
    dataset_dir = tmp_path / "dataset_bundle"
    dataset_dir.mkdir()
    for split in (
        "train.npz",
        "validation.npz",
        "same_layout_new_goals.npz",
    ):
        (dataset_dir / split).write_bytes(b"")

    args = SimpleNamespace(
        algorithm="q_learning",
        dataset=dataset_dir,
        validation_dataset=None,
        same_layout_dataset=None,
        experiment_name=None,
        experiment_root=None,
    )

    resolve_dataset_bundle_args(args)

    assert args.dataset_bundle_name == "dataset_bundle"


def test_resolve_dataset_bundle_args_requires_train_split(
    tmp_path,
):
    dataset_dir = tmp_path / "dataset_bundle"
    dataset_dir.mkdir()

    args = SimpleNamespace(
        algorithm="ppo",
        dataset=dataset_dir,
        validation_dataset=None,
        same_layout_dataset=None,
        experiment_name=None,
        experiment_root=tmp_path / "runs",
    )

    with pytest.raises(
        ValueError,
        match="must contain train.npz",
    ):
        resolve_dataset_bundle_args(args)


def test_train_experiment_run_parent_uses_dataset_metadata(
    tmp_path,
):
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    dataset_path = dataset_dir / "train.npz"
    dataset_path.write_bytes(b"")
    (
        dataset_dir / "metadata.json"
    ).write_text(
        json.dumps(
            {
                "train_mazes": 2000,
                "validation_mazes": 200,
                "test_mazes": 200,
                "tasks_per_maze": 5,
                "master_seed": 42,
            }
        )
    )

    assert default_experiment_run_parent_dir(
        experiment_name="dataset",
        dataset_path=dataset_path,
        algorithm="ppo",
        network_architecture="baseline",
        residual_layers=2,
        phase=TRAINING_PHASE,
        experiment_root=tmp_path / "runs",
    ) == (
        tmp_path
        / "runs"
        / "v1_dataset_2000x200x200_t5_seed42"
        / "training"
        / "ppo"
        / "cnn-baseline"
    )


def test_train_run_parent_preserves_descriptive_dataset_name_without_experiment(
    tmp_path,
):
    dataset_dir = tmp_path / "v4_handcrafted_mixed_es"
    dataset_dir.mkdir()
    dataset_path = dataset_dir / "train.npz"
    dataset_path.write_bytes(b"")
    (dataset_dir / "metadata.json").write_text(
        json.dumps({"split_mode": "mixed-family-es"})
    )

    assert default_experiment_run_parent_dir(
        experiment_name=None,
        dataset_path=dataset_path,
        algorithm="a2c",
        network_architecture="baseline",
        residual_layers=2,
        phase=TRAINING_PHASE,
        experiment_root=tmp_path / "runs",
    ) == (
        tmp_path
        / "runs"
        / "v4_handcrafted_mixed_es"
        / "training"
        / "a2c"
        / "cnn-baseline"
    )

def test_load_best_config_overrides_reads_algorithm_index(tmp_path):
    config_path = tmp_path / "best_config.json"
    config_path.write_text(
        json.dumps(
            {
                "dqn": {
                    "algorithm": "dqn",
                    "hyperparameters": {
                        "learning_rate": 0.001,
                    },
                },
                "ppo": {
                    "algorithm": "ppo",
                    "hyperparameters": {
                        "learning_rate": 0.0001,
                        "gamma": 0.97,
                        "task_batch_size": 32,
                        "rollout_group_size": 1,
                        "network_architecture": "residual",
                        "residual_layers": 3,
                        "kernel_size": 5,
                    },
                },
            }
        )
    )

    overrides = load_best_config_overrides(
        config_path,
        "ppo",
    )

    assert overrides.path == config_path
    assert overrides.hyperparameters == {
        "learning_rate": 0.0001,
        "gamma": 0.97,
        "kernel_size": 5,
    }
    assert overrides.task_batch_size == 32
    assert overrides.rollout_group_size == 1
    assert overrides.network_architecture == "residual"
    assert overrides.residual_layers == 3
    assert overrides.hyperparameters["kernel_size"] == 5


def test_load_best_config_overrides_reads_algorithm_file(tmp_path):
    config_path = tmp_path / "best_config_ppo.json"
    config_path.write_text(
        json.dumps(
            {
                "algorithm": "ppo",
                "hyperparameters": {
                    "learning_rate": 0.0001,
                },
                "task_batch_size": 64,
                "rollout_group_size": 1,
            }
        )
    )

    overrides = load_best_config_overrides(
        config_path,
        "ppo",
    )

    assert overrides.hyperparameters == {
        "learning_rate": 0.0001,
    }
    assert overrides.task_batch_size == 64
    assert overrides.rollout_group_size == 1


def test_initial_checkpoint_uses_source_best_config(tmp_path):
    checkpoint_path = (
        tmp_path
        / "training"
        / "ppo"
        / "best_checkpoint.pt"
    )
    checkpoint_path.parent.mkdir(parents=True)
    config_path = tmp_path / "tuning" / "best_config_ppo.json"
    config_path.parent.mkdir()
    config_path.write_text(
        json.dumps(
            {
                "algorithm": "ppo",
                "hyperparameters": {
                    "gamma": 0.965,
                    "gae_lambda": 0.88,
                },
                "task_batch_size": 64,
                "rollout_group_size": 1,
            }
        )
    )
    (checkpoint_path.parent / "training_summary.json").write_text(
        json.dumps(
            {
                "best_config_path": str(config_path),
            }
        )
    )

    overrides = load_initial_checkpoint_best_config_overrides(
        checkpoint_path,
        {
            "algorithm": "ppo",
            "hyperparameters": {
                "gamma": 0.99,
            },
        },
        "ppo",
    )

    assert overrides.path == config_path
    assert overrides.hyperparameters == {
        "gamma": 0.965,
        "gae_lambda": 0.88,
    }
    assert overrides.task_batch_size == 64
    assert overrides.rollout_group_size == 1


def test_initial_checkpoint_config_falls_back_to_checkpoint_metadata(
    tmp_path,
):
    checkpoint_path = (
        tmp_path
        / "training"
        / "a2c"
        / "best_checkpoint.pt"
    )
    checkpoint_path.parent.mkdir(parents=True)
    (checkpoint_path.parent / "training_summary.json").write_text(
        json.dumps(
            {
                "task_batch_size": 16,
                "rollout_group_size": 1,
                "network_architecture": "baseline",
                "residual_layers": 2,
            }
        )
    )

    overrides = load_initial_checkpoint_best_config_overrides(
        checkpoint_path,
        {
            "algorithm": "a2c",
            "hyperparameters": {
                "gamma": 0.959,
                "gae_lambda": 0.872,
            },
            "network_architecture": "baseline",
            "residual_layers": 2,
        },
        "a2c",
    )

    assert overrides.hyperparameters == {
        "gamma": 0.959,
        "gae_lambda": 0.872,
    }
    assert overrides.task_batch_size == 16
    assert overrides.rollout_group_size == 1
    assert overrides.network_architecture == "baseline"
    assert overrides.residual_layers == 2


def test_load_best_config_overrides_rejects_mismatched_algorithm(tmp_path):
    config_path = tmp_path / "best_config_dqn.json"
    config_path.write_text(
        json.dumps(
            {
                "algorithm": "dqn",
                "hyperparameters": {
                    "learning_rate": 0.001,
                },
            }
        )
    )

    with pytest.raises(
        ValueError,
        match="but --algo is 'ppo'",
    ):
        load_best_config_overrides(
            config_path,
            "ppo",
        )


def test_neural_hyperparameters_reject_tabular_agents():
    with pytest.raises(
        ValueError,
        match="only supported for DNN agents",
    ):
        validate_neural_hyperparameters(
            "q_learning",
            {
                "learning_rate": 0.001,
            },
        )


def test_dqn_accepts_train_frequency_hyperparameter():
    validate_neural_hyperparameters(
        "dqn",
        {
            "train_frequency": 64,
        },
    )


def test_configure_reproducibility_enables_deterministic_torch():
    configure_reproducibility(123)

    assert os.environ[
        "CUBLAS_WORKSPACE_CONFIG"
    ] == ":4096:8"
    assert torch.are_deterministic_algorithms_enabled()
    assert not torch.backends.cudnn.benchmark
    assert torch.backends.cudnn.deterministic
    assert not torch.backends.cuda.matmul.allow_tf32
    assert not torch.backends.cudnn.allow_tf32


def test_q_video_path_uses_task_directory_layout():
    assert q_video_path(
        algorithm="sarsa",
        task_index=7,
        run_dir=Path(
            "runs/tabular/v1/training/sarsa/tabular/"
            "run-20261208-000001"
        ),
    ) == Path(
        "runs/tabular/v1/training/sarsa/tabular/"
        "run-20261208-000001/q_value_plots/task_00007/"
        "task_00007_q_values.mp4"
    )


def test_default_tensorboard_dir_uses_latest_complete_run(
    monkeypatch,
    tmp_path,
):
    run_dir = write_complete_run(
        tmp_path,
        "v1_dataset",
        "ppo",
    )
    monkeypatch.setattr(
        "scripts.open_tensorboard.DEFAULT_EXPERIMENT_OUTPUT_ROOT",
        tmp_path,
    )

    assert default_tensorboard_dir(
        "ppo"
    ) == run_dir / "tensorboard"


def test_default_tensorboard_dir_accepts_exact_run_directory(
    tmp_path,
):
    run_dir = (
        tmp_path
        / "v1_dataset"
        / "training"
        / "ppo"
        / "cnn-baseline"
        / "run-20261208-000001"
    )
    run_dir.mkdir(parents=True)

    assert default_tensorboard_dir(
        "ppo",
        run_dir=run_dir,
    ) == run_dir / "tensorboard"


def test_default_tensorboard_dir_does_not_scan_unmanifested_directories(
    tmp_path,
    monkeypatch,
):
    (tmp_path / "ppo" / "tensorboard").mkdir(parents=True)
    monkeypatch.setattr(
        "scripts.open_tensorboard.DEFAULT_EXPERIMENT_OUTPUT_ROOT",
        tmp_path,
    )

    with pytest.raises(FileNotFoundError):
        default_tensorboard_dir("ppo")


def test_latest_event_file_uses_newest_tensorboard_file(tmp_path):
    logdir = tmp_path / "tensorboard"
    logdir.mkdir()

    older = logdir / "events.out.tfevents.1.host.1.0"
    newer = logdir / "events.out.tfevents.2.host.2.0"
    ignored = logdir / "metrics.csv"

    older.write_text("")
    newer.write_text("")
    ignored.write_text("")

    older_mtime = 100.0
    newer_mtime = 200.0
    older.touch()
    newer.touch()
    ignored.touch()
    import os

    os.utime(
        older,
        (older_mtime, older_mtime),
    )
    os.utime(
        newer,
        (newer_mtime, newer_mtime),
    )

    assert latest_event_file(logdir) == newer


def test_latest_logdir_links_single_event_file(tmp_path):
    event_file = tmp_path / "events.out.tfevents.1.host.1.0"
    event_file.write_text("event")

    logdir = latest_logdir(
        event_file=event_file,
        link_root=tmp_path / "links",
    )

    links = list(logdir.iterdir())
    assert len(links) == 1
    assert links[0].is_symlink()
    assert links[0].resolve() == event_file


def test_tensorboard_command_passes_through_extra_args():
    assert build_tensorboard_command(
        Path("/tmp/tb"),
        [
            "--port",
            "6007",
        ],
    ) == [
        "tensorboard",
        "--logdir",
        "/tmp/tb",
        "--port",
        "6007",
    ]


def test_tensorboard_defaults_off_for_all_agents():
    assert not tensorboard_default_enabled(
        "sarsa"
    )
    assert not tensorboard_default_enabled(
        "dqn"
    )


def test_tensorboard_episode_and_transition_tags_use_distinct_steps():
    writer = RecordingWriter()

    log_tensorboard_episode(
        writer=writer,
        metrics=make_metrics(),
        agent=EpsilonAgent(),
        transition_step=42,
    )

    tags = {
        tag: step
        for tag, _, step in writer.scalars
    }

    assert tags["by_rollout/return"] == 3
    assert tags["by_transition/return"] == 42
    assert tags["by_rollout/loss/total"] == 3
    assert tags["by_transition/policy/entropy"] == 42


def test_tensorboard_logs_entropy_coefficient_for_policy_agents():
    writer = RecordingWriter()

    log_tensorboard_episode(
        writer=writer,
        metrics=make_metrics(),
        agent=EntropyAgent(),
        transition_step=42,
    )

    assert (
        "by_rollout/agent/entropy_coefficient",
        0.05,
        3,
    ) in writer.scalars
    assert (
        "by_transition/agent/entropy_coefficient",
        0.05,
        42,
    ) in writer.scalars


def test_tensorboard_epoch_training_round_and_optimization_tags():
    writer = RecordingWriter()
    metrics = [
        make_metrics(
            episode=1,
            epoch=5,
        ),
        make_metrics(
            episode=2,
            epoch=5,
        ),
    ]

    log_tensorboard_epoch(
        writer=writer,
        epoch=5,
        epoch_metrics=metrics,
        agent=EpsilonAgent(),
    )
    log_tensorboard_training_round(
        writer=writer,
        training_round=6,
        round_metrics=metrics,
        agent=EpsilonAgent(),
    )
    log_tensorboard_optimization_epoch(
        writer=writer,
        optimization_epoch=8,
        round_metrics=metrics,
        agent=EpsilonAgent(),
    )

    tags = {
        tag: step
        for tag, _, step in writer.scalars
    }

    assert tags["by_dataset_epoch/mean_return"] == 5
    assert tags["by_training_round/mean_return"] == 6
    assert tags["by_optimization_epoch/mean_return"] == 8
    assert tags["by_optimization_epoch/loss/mean_policy"] == 8


def test_optimization_epoch_counts_match_algorithm_meaning():
    metrics = [
        make_metrics(),
    ]

    class PPOAgent:
        update_epochs = 4

    assert optimization_epochs_for_round(
        "a2c",
        object(),
        metrics,
    ) == 1
    assert optimization_epochs_for_round(
        "ppo",
        PPOAgent(),
        metrics,
    ) == 4
    assert optimization_epochs_for_round(
        "dqn",
        object(),
        metrics,
    ) == 4


def test_rollouts_per_task_converts_to_task_selection_passes():
    assert rollout_group_size_for_algorithm(
        "grpo",
        None,
    ) == 8
    assert rollout_group_size_for_algorithm(
        "ppo",
        None,
    ) == 1
    assert task_selection_passes_for_budget(
        rollouts_per_task=100,
        rollout_group_size=8,
    ) == 13
    assert task_selection_passes_for_budget(
        rollouts_per_task=100,
        rollout_group_size=1,
    ) == 100


@pytest.mark.parametrize(
    (
        "stopped_early",
        "completed",
        "requested",
        "status",
    ),
    [
        (True, 2, 3, "early_stopped"),
        (False, 3, 3, "completed"),
        (False, 4, 3, "completed"),
        (False, 2, 3, "interrupted"),
    ],
)
def test_training_summary_status(
    stopped_early,
    completed,
    requested,
    status,
):
    assert training_summary_status(
        stopped_early=stopped_early,
        completed=completed,
        requested=requested,
    ) == status


def test_rollout_group_size_rejects_non_positive_values():
    with pytest.raises(
        ValueError,
        match="positive",
    ):
        rollout_group_size_for_algorithm(
            "ppo",
            0,
        )


def test_rollout_group_size_rejects_grpo_singleton_group():
    with pytest.raises(
        ValueError,
        match="at least 2",
    ):
        rollout_group_size_for_algorithm(
            "grpo",
            1,
        )


def test_task_batch_size_can_override_dnn_defaults():
    assert task_batch_size_for_algorithm(
        "ppo",
        None,
    ) == 64
    assert task_batch_size_for_algorithm(
        "grpo",
        None,
    ) == 16
    assert task_batch_size_for_algorithm(
        "dqn",
        None,
    ) == 1
    assert task_batch_size_for_algorithm(
        "grpo",
        32,
    ) == 32


def test_task_batch_size_rejects_non_positive_values():
    with pytest.raises(
        ValueError,
        match="positive",
    ):
        task_batch_size_for_algorithm(
            "dqn",
            0,
        )


def test_validation_schedule_runs_every_epoch():
    assert should_validate_epoch(
        epoch=4,
        final_epoch=10,
    )
    assert should_validate_epoch(
        epoch=10,
        final_epoch=10,
    )
    assert not should_validate_epoch(
        epoch=11,
        final_epoch=10,
    )


def test_early_stopping_ignores_all_zero_startup_plateau():
    assert not should_stop_early(
        patience=4,
        checks_without_improvement=4,
        has_positive_validation_score=False,
    )
    assert not should_stop_early(
        patience=4,
        checks_without_improvement=5,
        has_positive_validation_score=False,
    )


def test_early_stopping_still_applies_after_positive_validation():
    assert should_stop_early(
        patience=4,
        checks_without_improvement=4,
        has_positive_validation_score=True,
    )
    assert not should_stop_early(
        patience=4,
        checks_without_improvement=3,
        has_positive_validation_score=True,
    )
    assert not should_stop_early(
        patience=None,
        checks_without_improvement=4,
        has_positive_validation_score=True,
    )


@pytest.mark.parametrize(
    ("base_patience", "rollout_group_size", "expected"),
    [
        (35, 1, 35),
        (35, 4, 9),
        (35, 8, 5),
        (35, 16, 3),
        (0, 16, 0),
        (None, 16, None),
    ],
)
def test_effective_early_stopping_patience_scales_by_group_size(
    base_patience,
    rollout_group_size,
    expected,
):
    assert effective_early_stopping_patience(
        base_patience,
        rollout_group_size,
    ) == expected


def test_append_validation_csv_migrates_legacy_schema(tmp_path):
    metrics_path = tmp_path / "validation_metrics.csv"
    metrics_path.write_text(
        "split,dataset_epoch,episodes,success_rate,"
        "average_episode_return,mean_path_efficiency,"
        "average_successful_path_efficiency\n"
        "validation,1,2,0.5,1.0,0.4,0.8\n"
    )

    append_validation_csv(
        metrics_path,
        {
            "split": "validation",
            "dataset_epoch": 2,
            "episodes": 2,
            "success_rate": 0.75,
            "average_episode_return": 1.0,
            "mean_path_efficiency": 0.6,
            "average_successful_path_efficiency": 0.8,
            "weighted_path_success": 0.7,
            "weighted_path_efficiency": 0.65,
        },
    )

    rows = metrics_path.read_text().splitlines()
    assert rows[0].endswith(
        "weighted_path_success,weighted_path_efficiency"
    )
    assert rows[1].endswith(",,")
    assert rows[2].endswith(",0.7,0.65")


def test_initialization_state_round_trips_neural_weights():
    source = torch.nn.Linear(3, 2)
    target = torch.nn.Linear(3, 2)
    with torch.no_grad():
        source.weight.fill_(0.25)
        source.bias.fill_(-0.5)

    state = agent_initialization_state_dict(
        "a2c",
        SimpleNamespace(network=source),
    )
    load_agent_initialization_state(
        "a2c",
        SimpleNamespace(network=target),
        state,
    )

    torch.testing.assert_close(
        target.weight,
        source.weight,
    )
    torch.testing.assert_close(
        target.bias,
        source.bias,
    )


def test_initialization_metric_splits_only_reports_initial_rows(
    tmp_path,
):
    metrics_path = tmp_path / "validation_metrics.csv"
    append_validation_csv(
        metrics_path,
        {
            "split": "initial_train",
            "dataset_epoch": 0,
            "episodes": 2,
            "success_rate": 0.5,
            "average_episode_return": 1.0,
            "mean_path_efficiency": 0.4,
            "average_successful_path_efficiency": 0.8,
            "weighted_path_success": 0.5,
            "weighted_path_efficiency": 0.4,
        },
    )
    append_validation_csv(
        metrics_path,
        {
            "split": "validation",
            "dataset_epoch": 1,
            "episodes": 2,
            "success_rate": 0.75,
            "average_episode_return": 1.0,
            "mean_path_efficiency": 0.6,
            "average_successful_path_efficiency": 0.8,
            "weighted_path_success": 0.7,
            "weighted_path_efficiency": 0.65,
        },
    )

    assert initialization_metric_splits(metrics_path) == {
        "initial_train",
    }


def test_replay_early_stopping_from_validation_metrics(
    tmp_path,
):
    metrics_path = tmp_path / "validation_metrics.csv"
    metrics_path.write_text(
        "split,dataset_epoch,episodes,success_rate,"
        "average_episode_return,mean_path_efficiency,"
        "average_successful_path_efficiency\n"
        "initial_validation,0,2,1.0,2.0,0.99,0.99\n"
        "validation,1,2,0.5,1.0,0.4,0.8\n"
        "same_layout,1,2,0.5,1.0,0.5,0.8\n"
        "validation,2,2,0.5,1.0,0.45,0.8\n"
        "validation,3,2,0.5,1.0,0.44,0.8\n"
        "validation,4,2,0.5,1.0,0.43,0.8\n"
    )

    replayed = (
        replay_early_stopping_from_validation_metrics(
            metrics_path,
            patience=2,
            min_delta=0.0,
        )
    )

    assert replayed["stopped_early"] is True
    assert replayed["stopped_epoch"] == 4
    assert replayed["best_validation"][
        "dataset_epoch"
    ] == 2
    assert replayed[
        "validation_checks_without_improvement"
    ] == 2
    assert replayed["latest_validation_by_split"][
        "same_layout"
    ]["mean_path_efficiency"] == 0.5
    assert [
        progress["row"]["dataset_epoch"]
        for progress in replayed["validation_progress"]
    ] == [1, 2, 3, 4]
    assert [
        progress["early_stopping_counter"]
        for progress in replayed["validation_progress"]
    ] == [0, 0, 1, 2]
    assert [
        progress["best_score"]
        for progress in replayed["validation_progress"]
    ] == [0.4, 0.45, 0.45, 0.45]


def test_train_greedy_validation_recorded_for_new_runs(
    tmp_path,
):
    assert should_record_train_greedy_validation(
        resuming=False,
        validation_metrics_path=(
            tmp_path / "validation_metrics.csv"
        ),
    )


def test_train_greedy_validation_skipped_for_legacy_resume(
    tmp_path,
):
    metrics_path = tmp_path / "validation_metrics.csv"
    metrics_path.write_text(
        "split,dataset_epoch,episodes,success_rate,"
        "average_episode_return,mean_path_efficiency,"
        "average_successful_path_efficiency\n"
        "validation,1,2,0.5,1.0,0.4,0.8\n"
        "same_layout,1,2,0.5,1.0,0.5,0.8\n"
    )

    assert not should_record_train_greedy_validation(
        resuming=True,
        validation_metrics_path=metrics_path,
    )


def test_train_greedy_validation_can_be_disabled(
    tmp_path,
):
    assert not should_record_train_greedy_validation(
        enabled=False,
        resuming=False,
        validation_metrics_path=(
            tmp_path / "validation_metrics.csv"
        ),
    )


def test_train_greedy_validation_continues_for_resume_with_split(
    tmp_path,
):
    metrics_path = tmp_path / "validation_metrics.csv"
    metrics_path.write_text(
        "split,dataset_epoch,episodes,success_rate,"
        "average_episode_return,mean_path_efficiency,"
        "average_successful_path_efficiency\n"
        "validation,1,2,0.5,1.0,0.4,0.8\n"
        "train_greedy,1,2,0.75,1.0,0.7,0.9\n"
    )

    assert should_record_train_greedy_validation(
        resuming=True,
        validation_metrics_path=metrics_path,
    )


def test_plot_validation_metrics_writes_split_curve(tmp_path):
    metrics_path = tmp_path / "validation_metrics.csv"
    metrics_path.write_text(
        "split,dataset_epoch,episodes,success_rate,"
        "average_episode_return,mean_path_efficiency,"
        "average_successful_path_efficiency\n"
        "validation,1,2,0.5,1.0,0.4,0.8\n"
        "same_layout,1,2,1.0,2.0,0.9,0.9\n"
    )
    output_path = tmp_path / "validation_metrics.png"

    plot_validation_metrics(
        metrics_path=metrics_path,
        output_path=output_path,
    )

    assert output_path.exists()
    assert output_path.stat().st_size > 0


def test_hierarchical_sampler_deduplicates_tasks_within_dataset_epoch():
    sampler = HierarchicalTaskSampler(
        task_indices=[0, 1, 2, 3],
        layout_indices=[0, 0, 1, 1],
        seed=1,
    )

    specs = sampler.sample_collection(
        collection_size=4,
        target_dataset_epochs=1,
    )
    task_indices = [
        spec.task_index
        for spec in specs
    ]
    layout_indices = [
        [0, 0, 1, 1][task_index]
        for task_index in task_indices
    ]

    assert len(task_indices) == 4
    assert len(set(task_indices)) == 4
    assert len(layout_indices) > len(
        set(layout_indices)
    )
    assert sampler.completed_dataset_epochs == 1


def test_hierarchical_sampler_continues_epoch_without_replacement_across_collections():
    sampler = HierarchicalTaskSampler(
        task_indices=[0, 1, 2, 3],
        layout_indices=[0, 0, 1, 1],
        seed=1,
    )

    first_specs = sampler.sample_collection(
        collection_size=3,
        target_dataset_epochs=2,
    )
    second_specs = sampler.sample_collection(
        collection_size=3,
        target_dataset_epochs=2,
    )

    epoch_one_tasks = [
        spec.task_index
        for spec in first_specs + second_specs
        if spec.dataset_epoch == 1
    ]
    epoch_two_tasks = [
        spec.task_index
        for spec in second_specs
        if spec.dataset_epoch == 2
    ]

    assert len(epoch_one_tasks) == 4
    assert set(epoch_one_tasks) == {
        0,
        1,
        2,
        3,
    }
    assert len(epoch_two_tasks) == 2


def test_hierarchical_sampler_state_round_trips():
    sampler = HierarchicalTaskSampler(
        task_indices=[0, 1, 2, 3],
        layout_indices=[0, 0, 1, 1],
        seed=1,
    )
    first_specs = sampler.sample_collection(
        collection_size=3,
        target_dataset_epochs=2,
    )

    restored = HierarchicalTaskSampler(
        task_indices=[0, 1, 2, 3],
        layout_indices=[0, 0, 1, 1],
        seed=999,
    )
    restored.load_state_dict(
        sampler.state_dict()
    )

    assert restored.current_dataset_epoch == (
        sampler.current_dataset_epoch
    )
    assert restored.completed_dataset_epochs == (
        sampler.completed_dataset_epochs
    )
    assert restored.seen_in_dataset_epoch == (
        sampler.seen_in_dataset_epoch
    )
    assert restored.rollout == sampler.rollout
    assert restored.sample_collection(
        collection_size=3,
        target_dataset_epochs=2,
    ) == sampler.sample_collection(
        collection_size=3,
        target_dataset_epochs=2,
    )
    assert first_specs


def test_tabular_agent_training_state_round_trips():
    agent = QLearningAgent(
        action_count=4,
        seed=1,
    )
    agent.update(
        state=(0, 0),
        action=2,
        reward=1.0,
        next_state=(0, 1),
        terminated=False,
    )
    state = agent_training_state_dict(
        "q_learning",
        agent,
    )

    restored = QLearningAgent(
        action_count=4,
        seed=999,
    )
    load_agent_training_state(
        "q_learning",
        restored,
        state,
    )

    original_q = agent.q_state_dict()
    restored_q = restored.q_state_dict()

    assert restored_q.keys() == original_q.keys()
    for key, values in original_q.items():
        np.testing.assert_array_equal(
            restored_q[key],
            values,
        )
    assert restored.rng.bit_generator.state == (
        agent.rng.bit_generator.state
    )


def test_training_state_saves_atomically_and_loads(
    tmp_path,
):
    path = tmp_path / "training_state.pt"
    state = {
        "version": 1,
        "payload": {
            "epoch": 3,
        },
    }

    save_training_state(
        path,
        state,
    )
    loaded = load_training_state(
        path,
        torch.device("cpu"),
    )

    assert loaded == state
    assert not path.with_suffix(
        ".pt.tmp"
    ).exists()


def test_runtime_rng_restore_accepts_non_cpu_byte_tensor():
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state().to(
            dtype=torch.int16
        ),
    }

    load_runtime_rng_state(state)


def test_training_state_metadata_rejects_changed_hyperparameters(
    tmp_path,
):
    args = SimpleNamespace(
        algorithm="dqn",
        dataset=tmp_path / "train.npz",
        fixed_index=None,
        max_steps=20,
        seed=42,
        rollouts_per_task=10,
        validation_dataset=tmp_path / "validation.npz",
        same_layout_dataset=None,
        validation_episodes=1,
        validation_all_tasks=False,
        early_stopping_patience=None,
        early_stopping_min_delta=0.0,
    )
    metadata = training_state_metadata(
        args=args,
        agent_hyperparameters={
            "learning_rate": 0.001,
            "gamma": 0.95,
            "batch_size": 32,
        },
        task_selection_pass_budget=10,
        task_batch_size=1,
        rollout_group_size=1,
    )
    changed_metadata = training_state_metadata(
        args=args,
        agent_hyperparameters={
            "learning_rate": 0.001,
            "gamma": 0.99,
            "batch_size": 32,
        },
        task_selection_pass_budget=10,
        task_batch_size=1,
        rollout_group_size=1,
    )

    with pytest.raises(
        RuntimeError,
        match=(
            "Stored training state does not match the "
            "requested training configuration"
        ),
    ):
        validate_training_state_metadata(
            {
                "metadata": metadata,
            },
            changed_metadata,
        )


def test_training_state_metadata_allows_early_stopping_override(
    tmp_path,
):
    args = SimpleNamespace(
        algorithm="ppo",
        dataset=tmp_path / "train.npz",
        fixed_index=None,
        max_steps=20,
        seed=42,
        rollouts_per_task=10,
        validation_dataset=tmp_path / "validation.npz",
        same_layout_dataset=None,
        validation_episodes=1,
        validation_all_tasks=False,
        early_stopping_patience=35,
        early_stopping_min_delta=0.0,
    )
    metadata = training_state_metadata(
        args=args,
        agent_hyperparameters={
            "learning_rate": 0.001,
            "gamma": 0.95,
        },
        task_selection_pass_budget=10,
        task_batch_size=64,
        rollout_group_size=1,
    )
    args.early_stopping_patience = 4
    args.early_stopping_min_delta = 0.01
    changed_metadata = training_state_metadata(
        args=args,
        agent_hyperparameters={
            "learning_rate": 0.001,
            "gamma": 0.95,
        },
        task_selection_pass_budget=10,
        task_batch_size=64,
        rollout_group_size=1,
    )

    validate_training_state_metadata(
        {
            "metadata": metadata,
        },
        changed_metadata,
        allowed_mismatches={
            "early_stopping_patience",
            "early_stopping_min_delta",
        },
    )


def test_training_state_metadata_allows_explicit_budget_override(
    tmp_path,
):
    args = SimpleNamespace(
        algorithm="dqn",
        dataset=tmp_path / "train.npz",
        fixed_index=None,
        max_steps=20,
        seed=42,
        rollouts_per_task=10,
        validation_dataset=tmp_path / "validation.npz",
        same_layout_dataset=None,
        validation_episodes=1,
        validation_all_tasks=False,
        early_stopping_patience=None,
        early_stopping_min_delta=0.0,
    )
    metadata = training_state_metadata(
        args=args,
        agent_hyperparameters={
            "learning_rate": 0.001,
            "gamma": 0.95,
            "batch_size": 32,
        },
        task_selection_pass_budget=10,
        task_batch_size=1,
        rollout_group_size=1,
    )
    requested_metadata = {
        **metadata,
        "rollouts_per_task": 20,
        "task_selection_pass_budget": 20,
    }

    validate_training_state_metadata(
        {
            "metadata": metadata,
        },
        requested_metadata,
        allowed_mismatches={
            "rollouts_per_task",
            "task_selection_pass_budget",
        },
    )


def test_apply_retroactive_resume_metadata_reuses_stored_config(
    tmp_path,
):
    args = SimpleNamespace(
        algorithm="ppo",
        dataset=Path("data/datasets/dataset_200x50x50_t5_seed42/train.npz"),
        fixed_index=None,
        max_steps=200,
        seed=42,
        rollouts_per_task=100,
        task_batch_size=None,
        rollout_group_size=None,
        validation_dataset=Path("data/datasets/dataset_200x50x50_t5_seed42/validation.npz"),
        same_layout_dataset=None,
        validation_episodes=200,
        validation_all_tasks=True,
        early_stopping_patience=35,
        early_stopping_min_delta=0.0,
    )
    metadata = {
        "algorithm": "ppo",
        "dataset": "data/generalization/train.npz",
        "fixed_index": None,
        "max_steps": 200,
        "seed": 42,
        "rollouts_per_task": 1000,
        "task_batch_size": 32,
        "rollout_group_size": 1,
        "validation_dataset": (
            "data/generalization/validation.npz"
        ),
        "same_layout_dataset": (
            "data/generalization/same_layout_new_goals.npz"
        ),
        "validation_interval": 5,
        "validation_episodes": 500,
        "validation_all_tasks": True,
        "agent_hyperparameters": {
            "learning_rate": 0.001,
        },
    }

    apply_retroactive_resume_metadata(
        args,
        metadata,
    )

    assert args.dataset == Path(
        "data/generalization/train.npz"
    )
    assert args.rollouts_per_task == 1000
    assert args.task_batch_size == 32
    assert args.rollout_group_size == 1
    assert args.validation_dataset == Path(
        "data/generalization/validation.npz"
    )
    assert args.same_layout_dataset == Path(
        "data/generalization/same_layout_new_goals.npz"
    )
    assert args.validation_episodes == 500
    assert args.early_stopping_patience == 35
