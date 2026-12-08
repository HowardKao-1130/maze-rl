"""Build one maze and compare trained agents in parallel."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import sys
from uuid import uuid4

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import matplotlib


def _configure_interactive_backend() -> None:
    """Prefer a GUI backend when the process has access to a display.

    Matplotlib is often configured globally for headless plot generation. The
    interactive editor should still choose a GUI backend for an ordinary
    desktop invocation, while preserving an explicit ``MPLBACKEND`` setting
    and keeping imports safe in headless test environments.
    """
    if os.environ.get("MPLBACKEND"):
        return
    if not (
        os.environ.get("DISPLAY")
        or os.environ.get("WAYLAND_DISPLAY")
    ):
        return
    try:
        from matplotlib._c_internal_utils import display_is_valid
    except ImportError:
        has_display = True
    else:
        has_display = display_is_valid()
    if not has_display:
        return
    try:
        matplotlib.use("QtAgg")
    except (ImportError, RuntimeError):
        # Let Matplotlib retain its configured backend. The canvas timer below
        # also works with other interactive Matplotlib backends.
        return


_configure_interactive_backend()

import matplotlib.pyplot as plt
from matplotlib.widgets import Button, RadioButtons, Slider, TextBox
import numpy as np
import torch

from maze_rl.envs.maze_env import MazeEnv
from maze_rl.evaluation.evaluator import choose_greedy_action
from maze_rl.maze.pathfinding import shortest_path_length
from scripts.evaluate import (
    checkpoint_encoder_configuration,
    checkpoint_network_configuration,
    create_agent,
    load_checkpoint,
)
from scripts.run_layout import (
    FINETUNING_PHASE,
    TRAINING_PHASE,
    iter_run_directories,
    run_checkpoint_path,
)


TARGET_ALGORITHMS = ("a2c", "dqn", "grpo", "ppo", "reinforce")
PANEL_ROWS = 2
PANEL_COLUMNS = 3
SOURCE_PANEL = (0, 0)
AGENT_PANEL_POSITIONS = (
    (0, 1),
    (0, 2),
    (1, 0),
    (1, 1),
    (1, 2),
)
DEFAULT_HEIGHT = 11
DEFAULT_WIDTH = 11
DEFAULT_MAX_STEPS = 200
DEFAULT_FRAME_INTERVAL_MS = 250
FRAME_INTERVAL_STEP_MS = 50
VALUE_FRAME_INTERVAL_MS = 400
VALUE_MAX_FRAME_INTERVAL_MS = 1200
DEFAULT_FAILURE_LOG = (
    REPO_ROOT / "runs" / "interactive_maze" / "failure_runs.jsonl"
)
RANDOM_TASK_SPLITS = {
    "train": ("train.npz", "train_tune.npz"),
    "val": (
        "validation.npz",
        "validation_tune.npz",
        "validation_natural.npz",
    ),
}
LOOP_REPEAT_LIMIT = 3
ACTION_DELTAS = {
    0: (0, -1),
    1: (0, 1),
    2: (-1, 0),
    3: (1, 0),
}
ACTION_LABELS = ("up", "down", "left", "right")
VALUE_HIGHLIGHT = (1.0, 1.0, 0.0)


@dataclass(frozen=True)
class AvailableAgent:
    name: str
    algorithm: str
    tier: str
    checkpoint: Path
    model_variant: str = "unknown"
    dataset_name: str = "unknown"
    phase: str = TRAINING_PHASE
    run_id: str = "unknown"
    parent_checkpoint: str | None = None

    @property
    def version(self) -> str:
        prefix = f"{self.algorithm}_"
        if self.name.startswith(prefix):
            return self.name[len(prefix):]
        return self.tier


@dataclass(frozen=True)
class SampledTask:
    layout: np.ndarray
    start: tuple[int, int]
    goal: tuple[int, int]
    source: Path


@dataclass
class MazeRunState:
    row: int
    column: int
    algorithm: str
    option: AvailableAgent | None
    axis: object
    image: object
    layout: np.ndarray | None = None
    environment: MazeEnv | None = None
    agent: object | None = None
    start: tuple[int, int] | None = None
    goal: tuple[int, int] | None = None
    agent_position: tuple[int, int] | None = None
    current_observation: np.ndarray | None = None
    current_action_values: np.ndarray | None = None
    value_position: tuple[int, int] | None = None
    rollout_positions: list[tuple[int, int]] = field(default_factory=list)
    rollout_actions: list[int] = field(default_factory=list)
    rollout_info: list[dict] = field(default_factory=list)
    visited_positions: dict[tuple[int, int], int] = field(
        default_factory=dict
    )
    face_annotation: object | None = None
    message_annotation: object | None = None
    value_annotations: list[object] = field(default_factory=list)
    outcome_face: str | None = None
    load_error: str | None = None


class TaskRowTextBox(TextBox):
    """TextBox with a resize handler compatible with Matplotlib 3.11."""

    def _resize(self, _event) -> None:
        self.stop_typing()


def _agent_panel_positions(agent_count: int) -> tuple[tuple[int, int], ...]:
    return tuple(
        (
            (index + 1) // PANEL_COLUMNS,
            (index + 1) % PANEL_COLUMNS,
        )
        for index in range(agent_count)
    )


def discover_available_agents(
    repo_root: Path = REPO_ROOT,
    algorithm: str | None = None,
) -> list[AvailableAgent]:
    """Find completed checkpoints for the requested or latest algorithms.

    Dataset directories are discovered rather than hard-coded. Without an
    algorithm filter, the highest numbered version is selected for each target
    algorithm. With a filter, every completed dataset/phase lineage of that
    algorithm is returned. Incomplete runs are ignored, and repeated runs for
    one lineage are reduced to the latest completed run.
    """
    candidates: list[
        tuple[str, str, str, str, str, Path, Path, dict]
    ] = []
    runs_root = repo_root / "runs" / "dnn"
    for dataset_root in sorted(runs_root.iterdir() if runs_root.is_dir() else []):
        if not dataset_root.is_dir():
            continue
        dataset_name = dataset_root.name
        version = _dataset_version(dataset_name)
        if version is None:
            continue

        for run_dir, manifest in iter_run_directories(
            runs_root,
            dataset_name=dataset_name,
        ):
            candidate_algorithm = manifest.get("algorithm")
            if candidate_algorithm not in TARGET_ALGORITHMS:
                continue
            if (
                algorithm is not None
                and candidate_algorithm != algorithm
            ):
                continue
            if manifest.get("status") not in {
                "completed",
                "early_stopped",
            }:
                continue
            checkpoint = run_checkpoint_path(
                run_dir,
                candidate_algorithm,
            )
            if not checkpoint.is_file():
                continue
            candidates.append(
                (
                    candidate_algorithm,
                    version,
                    dataset_name,
                    str(manifest.get("model_variant", "unknown")),
                    str(manifest.get("phase", TRAINING_PHASE)),
                    run_dir,
                    checkpoint,
                    manifest,
                )
            )

    selected_candidates: dict[
        tuple[str, str, str, str, str],
        tuple[str, str, str, str, str, Path, Path, dict],
    ] = {}
    for candidate in candidates:
        (
            candidate_algorithm,
            version,
            dataset_name,
            model_variant,
            phase,
            run_dir,
            _checkpoint,
            _manifest,
        ) = candidate
        key = (
            candidate_algorithm,
            version,
            dataset_name,
            model_variant,
            phase,
        )
        current = selected_candidates.get(key)
        if current is None or (
            _candidate_run_sort_key(candidate)
            > _candidate_run_sort_key(current)
        ):
            selected_candidates[key] = candidate
    candidates = list(selected_candidates.values())

    if algorithm is None:
        latest_by_algorithm: dict[
            str,
            tuple[str, str, str, str, str, Path, Path, dict],
        ] = {}
        for candidate in candidates:
            candidate_algorithm = candidate[0]
            current = latest_by_algorithm.get(candidate_algorithm)
            if current is None or (
                _version_sort_key(candidate)
                > _version_sort_key(current)
            ):
                latest_by_algorithm[candidate_algorithm] = candidate
        candidates = list(latest_by_algorithm.values())

    duplicate_versions: dict[tuple[str, str], int] = {}
    for candidate_algorithm, version, *_rest in candidates:
        key = (candidate_algorithm, version)
        duplicate_versions[key] = duplicate_versions.get(key, 0) + 1

    available_agents = []
    used_names: set[str] = set()
    for (
        candidate_algorithm,
        version,
        dataset_name,
        model_variant,
        phase,
        run_dir,
        checkpoint,
        manifest,
    ) in candidates:
        label = version
        if (
            duplicate_versions[(candidate_algorithm, version)] > 1
            or phase == FINETUNING_PHASE
        ):
            label = f"{version}_{_dataset_descriptor(dataset_name, version)}"
        if phase == FINETUNING_PHASE:
            label = f"{label}_finetuned"
        name = f"{candidate_algorithm}_{label}"
        if name in used_names:
            suffix = 2
            while f"{name}_{suffix}" in used_names:
                suffix += 1
            name = f"{name}_{suffix}"
        used_names.add(name)
        available_agents.append(
            AvailableAgent(
                name=name,
                algorithm=candidate_algorithm,
                tier=name[len(candidate_algorithm) + 1 :],
                checkpoint=checkpoint,
                model_variant=model_variant,
                dataset_name=dataset_name,
                phase=phase,
                run_id=str(manifest.get("run_id", run_dir.name)),
                parent_checkpoint=_parent_checkpoint(manifest),
            )
        )

    return sorted(
        available_agents,
        key=lambda option: (
            TARGET_ALGORITHMS.index(option.algorithm),
            _version_label_sort_key(option.version),
            option.name,
        ),
    )


_DATASET_VERSION_PATTERN = re.compile(r"^(v\d+)(?:_|$)")


def _dataset_version(dataset_name: str) -> str | None:
    match = _DATASET_VERSION_PATTERN.match(dataset_name)
    return None if match is None else match.group(1)


def _version_sort_key(
    candidate: tuple[str, str, str, str, str, Path, Path, dict],
) -> tuple[int, int, str]:
    (
        _algorithm,
        version,
        dataset_name,
        _variant,
        _phase,
        run_dir,
        _checkpoint,
        _manifest,
    ) = candidate
    return int(version[1:]), run_dir.stat().st_mtime_ns, dataset_name


def _candidate_run_sort_key(
    candidate: tuple[str, str, str, str, str, Path, Path, dict],
) -> tuple[int, str]:
    run_dir = candidate[5]
    return run_dir.stat().st_mtime_ns, run_dir.name


def _parent_checkpoint(manifest: dict) -> str | None:
    initialization = manifest.get("initialization")
    if not isinstance(initialization, dict):
        return None
    parent_checkpoint = initialization.get("parent_checkpoint")
    return (
        parent_checkpoint
        if isinstance(parent_checkpoint, str)
        else None
    )


def _version_label_sort_key(version: str) -> tuple[int, str]:
    match = _DATASET_VERSION_PATTERN.match(version)
    if match is None:
        return -1, version
    return int(match.group(1)[1:]), version


def _dataset_descriptor(dataset_name: str, version: str) -> str:
    descriptor = dataset_name[len(version):].lstrip("_")
    descriptor = re.sub(r"[^A-Za-z0-9]+", "_", descriptor).strip("_")
    return descriptor or "variant"


def _dataset_tier(
    repo_root: Path,
    dataset_name: str,
) -> str | None:
    """Infer the low/med/high label from dataset metadata and naming."""
    metadata_path = (
        repo_root
        / "data"
        / "datasets"
        / dataset_name
        / "metadata.json"
    )
    metadata = {}
    if metadata_path.exists():
        try:
            metadata = json.loads(metadata_path.read_text())
        except (OSError, json.JSONDecodeError):
            metadata = {}

    if metadata.get("stratify") is True or "dedupe" in dataset_name:
        return "high"

    train_mazes = metadata.get("train_mazes")
    if train_mazes is None:
        if "5000x" in dataset_name:
            train_mazes = 5000
        elif "2000x" in dataset_name:
            train_mazes = 2000

    if train_mazes is None:
        return None
    return "med" if int(train_mazes) >= 5000 else "low"


def _v3_dataset_directory(
    repo_root: Path = REPO_ROOT,
) -> Path:
    dataset_root = repo_root / "data" / "datasets"
    candidates = sorted(
        path
        for path in dataset_root.glob("*")
        if path.is_dir()
        and _dataset_tier(repo_root, path.name) == "high"
        and any(
            (path / filename).exists()
            for filenames in RANDOM_TASK_SPLITS.values()
            for filename in filenames
        )
    )
    if not candidates:
        raise FileNotFoundError(
            "No completed v3/high-tier dataset was found under "
            f"{dataset_root}."
        )
    return candidates[-1]


def load_random_v3_task(
    split: str,
    repo_root: Path = REPO_ROOT,
) -> SampledTask:
    """Load an unseeded random task from the v3 train or val splits."""
    if split not in RANDOM_TASK_SPLITS:
        raise ValueError(
            f"Unknown random task split {split!r}; choose 'train' or 'val'."
        )

    dataset_directory = _v3_dataset_directory(repo_root)
    split_paths = [
        dataset_directory / filename
        for filename in RANDOM_TASK_SPLITS[split]
        if (dataset_directory / filename).exists()
    ]
    if not split_paths:
        raise FileNotFoundError(
            f"No {split} task split was found in {dataset_directory}."
        )

    counts = []
    total_tasks = 0
    for path in split_paths:
        with np.load(path) as dataset:
            count = len(dataset["starts"])
        counts.append(count)
        total_tasks += count

    selected_index = secrets.randbelow(total_tasks)
    selected_path = split_paths[0]
    for path, count in zip(split_paths, counts):
        if selected_index < count:
            selected_path = path
            break
        selected_index -= count

    with np.load(selected_path) as dataset:
        layout_index = int(dataset["layout_indices"][selected_index])
        layout = np.array(
            dataset["layouts"][layout_index],
            dtype=np.uint8,
            copy=True,
        )
        start = tuple(
            int(value) for value in dataset["starts"][selected_index]
        )
        goal = tuple(
            int(value) for value in dataset["goals"][selected_index]
        )
    return SampledTask(
        layout=layout,
        start=start,
        goal=goal,
        source=selected_path,
    )


def load_recorded_task(
    row: int,
    failure_log_path: Path = DEFAULT_FAILURE_LOG,
) -> SampledTask:
    """Load the one-based task configuration stored in a failure-log row."""
    if row <= 0:
        raise ValueError("The recorded task row must be a positive integer.")

    path = Path(failure_log_path).expanduser()
    try:
        with path.open("r", encoding="utf-8") as input_file:
            for line_number, line in enumerate(input_file, start=1):
                if line_number != row:
                    continue
                if not line.strip():
                    raise ValueError(
                        f"Recorded task row {row} is empty."
                    )
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"Recorded task row {row} is not valid JSON."
                    ) from error
                return _task_from_record(record, row, path)
    except FileNotFoundError as error:
        raise FileNotFoundError(
            f"Interactive maze failure log does not exist: {path}"
        ) from error
    except OSError as error:
        raise OSError(
            f"Could not read interactive maze failure log {path}: {error}"
        ) from error

    raise IndexError(f"Interactive maze failure log has no row {row}.")


def _task_from_record(
    record: object,
    row: int,
    source: Path,
) -> SampledTask:
    if not isinstance(record, dict):
        raise ValueError(f"Recorded task row {row} is not an object.")
    maze = record.get("maze")
    if not isinstance(maze, dict):
        raise ValueError(
            f"Recorded task row {row} does not contain a maze config."
        )

    try:
        raw_layout = np.asarray(maze["layout"])
        raw_start = maze["start"]
        raw_goal = maze["goal"]
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            f"Recorded task row {row} is missing layout, start, or goal."
        ) from error

    if raw_layout.ndim != 2 or raw_layout.size == 0:
        raise ValueError(
            f"Recorded task row {row} has an invalid maze layout."
        )
    try:
        layout = raw_layout.astype(np.uint8)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(
            f"Recorded task row {row} has an invalid maze layout."
        ) from error
    if not np.array_equal(raw_layout, layout) or not np.isin(
        layout,
        (0, 1),
    ).all():
        raise ValueError(
            f"Recorded task row {row} has an invalid maze layout."
        )

    start = _recorded_position(raw_start, "start", row, layout.shape)
    goal = _recorded_position(raw_goal, "goal", row, layout.shape)
    if start == goal:
        raise ValueError(
            f"Recorded task row {row} has identical start and goal cells."
        )
    if layout[start] or layout[goal]:
        raise ValueError(
            f"Recorded task row {row} places start or goal on a wall."
        )

    return SampledTask(
        layout=layout.copy(),
        start=start,
        goal=goal,
        source=source,
    )


def _recorded_position(
    value: object,
    name: str,
    row: int,
    shape: tuple[int, int],
) -> tuple[int, int]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(
            f"Recorded task row {row} has an invalid {name} position."
        )
    try:
        position = (int(value[0]), int(value[1]))
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(
            f"Recorded task row {row} has an invalid {name} position."
        ) from error
    if not (0 <= position[0] < shape[0] and 0 <= position[1] < shape[1]):
        raise ValueError(
            f"Recorded task row {row} has an out-of-bounds {name} position."
        )
    return position


def parse_args(
    argv: list[str] | None = None,
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build one maze and compare trained agents "
            "in parallel."
        )
    )
    parser.add_argument(
        "--height",
        type=int,
        default=DEFAULT_HEIGHT,
        help=f"Maze height (default: {DEFAULT_HEIGHT}).",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=DEFAULT_WIDTH,
        help=f"Maze width (default: {DEFAULT_WIDTH}).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=DEFAULT_MAX_STEPS,
        help=f"Maximum inference steps (default: {DEFAULT_MAX_STEPS}).",
    )
    parser.add_argument(
        "--interval",
        type=int,
        default=DEFAULT_FRAME_INTERVAL_MS,
        help=(
            "Milliseconds between animation frames "
            f"(default: {DEFAULT_FRAME_INTERVAL_MS})."
        ),
    )
    parser.add_argument(
        "--value",
        action="store_true",
        help=(
            "Show a value or action-score overlay for each free cell; "
            f"value mode uses at least {VALUE_FRAME_INTERVAL_MS} ms per frame."
        ),
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Torch device for inference (default: cpu).",
    )
    parser.add_argument(
        "--algo",
        dest="algorithm",
        default=None,
        help=(
            "Show every available version of one algorithm instead of the "
            "latest version of each algorithm."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Agent seed used for deterministic tie-breaking.",
    )
    parser.add_argument(
        "--failure-log",
        type=Path,
        default=DEFAULT_FAILURE_LOG,
        help=(
            "JSONL path for interactive inference run records "
            f"(default: {DEFAULT_FAILURE_LOG})."
        ),
    )
    args = parser.parse_args(argv)

    if args.height <= 0 or args.width <= 0:
        parser.error("--height and --width must be positive.")
    if args.height == 1 and args.width == 1:
        parser.error("The maze needs at least two cells.")
    if args.max_steps <= 0:
        parser.error("--max-steps must be positive.")
    if args.interval <= 0:
        parser.error("--interval must be positive.")
    return args


def _default_positions(
    height: int,
    width: int,
) -> tuple[tuple[int, int], tuple[int, int]]:
    return (0, 0), (height - 1, width - 1)


class InteractiveMazeApp:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        discovered_agents = discover_available_agents(
            algorithm=args.algorithm,
        )
        if args.algorithm is None:
            options_by_algorithm = {
                option.algorithm: option
                for option in discovered_agents
            }
            panel_specs = [
                (algorithm, options_by_algorithm.get(algorithm))
                for algorithm in TARGET_ALGORITHMS
            ]
        else:
            panel_specs = [
                (option.algorithm, option)
                for option in discovered_agents
            ]
            if not panel_specs:
                panel_specs = [(args.algorithm, None)]

        self.available_agents = discovered_agents
        self.maze = np.zeros(
            (args.height, args.width),
            dtype=np.uint8,
        )
        self.start, self.goal = _default_positions(
            args.height,
            args.width,
        )
        self.mode = "Wall"
        self._wall_drag_active = False
        self._wall_drag_value: int | None = None
        self._last_wall_position: tuple[int, int] | None = None
        self._edit_invalidated_runs = False
        self.inference_timer = None
        self.device = torch.device(args.device)
        self.agent_cache = {}
        self.preloaded_agents = {}
        self.failure_log_path = args.failure_log.expanduser().resolve()
        self.recorded_failure_keys = self._load_recorded_failure_keys()
        self.current_run_record: dict | None = None

        panel_rows = max(
            PANEL_ROWS,
            (len(panel_specs) + 1 + PANEL_COLUMNS - 1) // PANEL_COLUMNS,
        )
        self.figure, axes = plt.subplots(
            panel_rows,
            PANEL_COLUMNS,
            figsize=(14, 4.5 * panel_rows),
            squeeze=False,
        )
        self.figure.subplots_adjust(
            left=0.04,
            right=0.98,
            bottom=0.06,
            top=0.74,
            wspace=0.28,
            hspace=0.38,
        )
        self.source_axis = axes[SOURCE_PANEL]
        self.source_image = self._install_grid_axis(
            self.source_axis,
            self._render_grid(
                self.maze,
                self.start,
                self.goal,
                None,
            ),
            self._source_title(),
        )
        self.panel_states: list[MazeRunState] = []
        for (row, column), (algorithm, option) in zip(
            _agent_panel_positions(len(panel_specs)),
            panel_specs,
        ):
            axis = axes[row, column]
            image = self._install_grid_axis(
                axis,
                self._blank_grid(),
                self._initial_panel_title(algorithm, option),
            )
            self.panel_states.append(
                MazeRunState(
                    row=row,
                    column=column,
                    algorithm=algorithm,
                    option=option,
                    axis=axis,
                    image=image,
                )
            )

        self.status_text = self.figure.text(
            0.04,
            0.965,
            "",
            fontsize=10,
            ha="left",
            va="top",
        )
        source_bbox = self.source_axis.get_position()
        agent_bbox = axes[0, 1].get_position()
        edit_group_width = 0.36
        edit_group_height = 0.15
        edit_group_center_x = (source_bbox.x0 + source_bbox.x1) / 2
        edit_group_y = 0.79
        edit_group_x = edit_group_center_x - edit_group_width / 2
        edit_group_axis = self.figure.add_axes(
            [
                edit_group_x,
                edit_group_y,
                edit_group_width,
                edit_group_height,
            ]
        )
        edit_group_axis.set_facecolor("#f5f5f5")
        edit_group_axis.set_xticks([])
        edit_group_axis.set_yticks([])
        edit_group_axis.set_title("Edit mode", fontsize=10, pad=4)
        self.edit_group_axis = edit_group_axis

        radio_axis = self.figure.add_axes(
            [
                edit_group_x + 0.01,
                edit_group_y + 0.02,
                0.13,
                0.10,
            ],
            facecolor="none",
        )
        self.mode_radio = RadioButtons(
            radio_axis,
            ("Wall", "Start", "Goal"),
            active=0,
            radio_props={"s": [100]},
        )
        for spine in radio_axis.spines.values():
            spine.set_visible(False)
        self.mode_radio.on_clicked(self._set_mode)

        random_button_x = edit_group_x + 0.145
        random_button_width = 0.11
        random_button_height = 0.035
        random_button_gap = 0.02
        random_val_y = edit_group_y + 0.03
        random_train_y = (
            random_val_y + random_button_height + random_button_gap
        )
        random_train_axis = self.figure.add_axes(
            [
                random_button_x,
                random_train_y,
                random_button_width,
                random_button_height,
            ]
        )
        self.random_train_button = Button(
            random_train_axis,
            "Load random train",
            color="#6a1b9a",
            hovercolor="#8e24aa",
        )
        self.random_train_button.label.set_color("white")
        self.random_train_button.label.set_fontsize(7)
        self.random_train_button.on_clicked(
            lambda _event: self._load_random_task("train")
        )
        random_val_axis = self.figure.add_axes(
            [
                random_button_x,
                random_val_y,
                random_button_width,
                random_button_height,
            ]
        )
        self.random_val_button = Button(
            random_val_axis,
            "Load random val",
            color="#6a1b9a",
            hovercolor="#8e24aa",
        )
        self.random_val_button.label.set_color("white")
        self.random_val_button.label.set_fontsize(7)
        self.random_val_button.on_clicked(
            lambda _event: self._load_random_task("val")
        )
        transform_button_y = edit_group_y + 0.005
        transform_button_width = 0.052
        transform_button_gap = 0.006
        rotate_button_axis = self.figure.add_axes(
            [
                random_button_x,
                transform_button_y,
                transform_button_width,
                0.025,
            ]
        )
        self.rotate_button = Button(
            rotate_button_axis,
            "Rotate",
            color="#455a64",
            hovercolor="#607d8b",
        )
        self.rotate_button.label.set_color("white")
        self.rotate_button.label.set_fontsize(7)
        self.rotate_button.on_clicked(self._rotate_task)
        flip_button_axis = self.figure.add_axes(
            [
                random_button_x
                + transform_button_width
                + transform_button_gap,
                transform_button_y,
                transform_button_width,
                0.025,
            ]
        )
        self.flip_button = Button(
            flip_button_axis,
            "Flip",
            color="#455a64",
            hovercolor="#607d8b",
        )
        self.flip_button.label.set_color("white")
        self.flip_button.label.set_fontsize(7)
        self.flip_button.on_clicked(self._flip_task)
        invert_button_axis = self.figure.add_axes(
            [
                random_button_x
                + 2 * (transform_button_width + transform_button_gap),
                transform_button_y,
                transform_button_width,
                0.025,
            ]
        )
        self.invert_button = Button(
            invert_button_axis,
            "Invert",
            color="#455a64",
            hovercolor="#607d8b",
        )
        self.invert_button.label.set_color("white")
        self.invert_button.label.set_fontsize(7)
        self.invert_button.on_clicked(self._invert_task)
        button_height = 0.055
        button_y = edit_group_y + (edit_group_height - button_height) / 2
        button_gap = 0.015
        run_width = 0.10
        reset_width = 0.08
        clear_width = 0.09
        fill_width = 0.09
        run_x = agent_bbox.x0
        row_y = button_y + button_height + button_gap
        row_textbox_axis = self.figure.add_axes(
            [run_x, row_y, 0.12, random_button_height]
        )
        self.row_textbox = TaskRowTextBox(
            row_textbox_axis,
            "Log row: ",
            initial="1",
        )
        self.row_textbox.label.set_fontsize(7)
        self.row_textbox.on_submit(
            self._load_recorded_task_from_input
        )
        row_button_axis = self.figure.add_axes(
            [run_x + 0.125, row_y, 0.085, random_button_height]
        )
        self.load_row_button = Button(
            row_button_axis,
            "Load row",
            color="#6a1b9a",
            hovercolor="#8e24aa",
        )
        self.load_row_button.label.set_color("white")
        self.load_row_button.label.set_fontsize(7)
        self.load_row_button.on_clicked(
            self._load_recorded_task_from_input
        )
        if getattr(args, "value", False):
            animation_speed_axis = self.figure.add_axes(
                [run_x + 0.22, row_y, 0.34, random_button_height]
            )
            animation_interval = min(
                self._animation_interval(),
                VALUE_MAX_FRAME_INTERVAL_MS,
            )
            self.animation_slider = Slider(
                animation_speed_axis,
                "Animation speed",
                valmin=VALUE_FRAME_INTERVAL_MS,
                valmax=VALUE_MAX_FRAME_INTERVAL_MS,
                valinit=animation_interval,
                valstep=FRAME_INTERVAL_STEP_MS,
                valfmt="%0.0f ms",
                color="#2e7d32",
            )
            self.animation_slider.ax.invert_xaxis()
            self.animation_slider.on_changed(
                self._on_animation_speed_changed
            )
        run_axis = self.figure.add_axes(
            [run_x, button_y, run_width, button_height]
        )
        self.run_button = Button(
            run_axis,
            "Run inference",
            color="#2e7d32",
            hovercolor="#43a047",
        )
        self.run_button.on_clicked(self._run_inference)

        reset_axis = self.figure.add_axes(
            [
                run_x + run_width + button_gap,
                button_y,
                reset_width,
                button_height,
            ]
        )
        self.reset_button = Button(
            reset_axis,
            "Reset run",
            color="#1565c0",
            hovercolor="#1e88e5",
        )
        self.reset_button.on_clicked(self._reset_run)

        clear_axis = self.figure.add_axes(
            [
                run_x + run_width + reset_width + 2 * button_gap,
                button_y,
                clear_width,
                button_height,
            ]
        )
        self.clear_button = Button(
            clear_axis,
            "Clear walls",
            color="#c62828",
            hovercolor="#e53935",
        )
        self.clear_button.on_clicked(self._clear_walls)
        fill_axis = self.figure.add_axes(
            [
                run_x
                + run_width
                + reset_width
                + clear_width
                + 3 * button_gap,
                button_y,
                fill_width,
                button_height,
            ]
        )
        self.fill_button = Button(
            fill_axis,
            "Fill walls",
            color="#ef6c00",
            hovercolor="#fb8c00",
        )
        self.fill_button.on_clicked(self._fill_walls)
        for button in (
            self.run_button,
            self.reset_button,
            self.clear_button,
            self.fill_button,
        ):
            button.label.set_color("white")

        self.figure.canvas.mpl_connect(
            "button_press_event",
            self._on_grid_click,
        )
        self.figure.canvas.mpl_connect(
            "motion_notify_event",
            self._on_grid_motion,
        )
        self.figure.canvas.mpl_connect(
            "button_release_event",
            self._on_grid_release,
        )
        self._preload_agents()

    def _process_gui_events(self) -> None:
        self.figure.canvas.flush_events()

    def _load_agent(
        self,
        option: AvailableAgent,
        environment: MazeEnv,
    ):
        if not option.checkpoint.exists():
            raise FileNotFoundError(
                f"Checkpoint does not exist: {option.checkpoint}"
            )

        cache_key = (
            option.name,
            self.args.height,
            self.args.width,
            str(self.device),
        )
        if cache_key in self.agent_cache:
            return self.agent_cache[cache_key]

        network_architecture, residual_layers = (
            checkpoint_network_configuration(
                option.algorithm,
                option.checkpoint,
                self.device,
            )
        )
        encoder_configuration = checkpoint_encoder_configuration(
            option.algorithm,
            option.checkpoint,
            self.device,
        )
        agent = create_agent(
            algorithm=option.algorithm,
            env=environment,
            device=self.device,
            seed=self.args.seed,
            network_architecture=network_architecture,
            residual_layers=residual_layers,
            **encoder_configuration,
        )
        try:
            load_checkpoint(
                option.algorithm,
                option.checkpoint,
                agent,
                self.device,
            )
        except RuntimeError as error:
            raise ValueError(
                "The checkpoint shape does not match the selected maze "
                f"size ({self.args.height}×{self.args.width}). "
                "Use a checkpoint trained for this grid size."
            ) from error

        for network_name in ("online_network", "policy", "network"):
            network = getattr(agent, network_name, None)
            if network is not None:
                network.eval()
        self.agent_cache[cache_key] = agent
        return agent

    def _source_title(self) -> str:
        optimal_steps = shortest_path_length(
            self.maze,
            self.start,
            self.goal,
        )
        if optimal_steps is None:
            return "Build maze (0, 0) (optimal: unavailable)"
        return (
            f"Build maze (0, 0) (optimal: {optimal_steps} steps)"
        )

    def _configure_grid_axis(self, axis) -> None:
        axis.set_xticks(np.arange(self.args.width))
        axis.set_yticks(np.arange(self.args.height))
        axis.set_xticklabels([])
        axis.set_yticklabels([])
        axis.set_xticks(
            np.arange(-0.5, self.args.width, 1),
            minor=True,
        )
        axis.set_yticks(
            np.arange(-0.5, self.args.height, 1),
            minor=True,
        )
        axis.grid(
            which="minor",
            color="#888888",
            linewidth=0.8,
        )
        axis.tick_params(
            which="both",
            bottom=False,
            left=False,
        )
        axis.set_xlim(-0.5, self.args.width - 0.5)
        axis.set_ylim(self.args.height - 0.5, -0.5)

    def _transform_task(self, transform: str) -> None:
        old_shape = self.maze.shape
        self._invalidate_runs()

        if transform == "rotate":
            old_width = old_shape[1]
            self.maze = np.rot90(self.maze, k=1).copy()

            def transform_position(position):
                return old_width - 1 - position[1], position[0]

            description = "Rotated task 90° counterclockwise."
        elif transform == "flip":
            old_width = old_shape[1]
            self.maze = np.fliplr(self.maze).copy()

            def transform_position(position):
                return position[0], old_width - 1 - position[1]

            description = "Flipped task horizontally."
        elif transform == "invert":
            self.start, self.goal = self.goal, self.start
            description = "Swapped start and goal."
        else:
            raise ValueError(f"Unknown task transform: {transform}")

        if transform != "invert":
            self.start = transform_position(self.start)
            self.goal = transform_position(self.goal)
        self.args.height, self.args.width = self.maze.shape

        self._configure_grid_axis(self.source_axis)
        for state in self.panel_states:
            state.image.set_data(self._blank_grid())
            self._configure_grid_axis(state.axis)
            self._render_panel(state)
        self._render_source()

        if self.maze.shape != old_shape:
            self.agent_cache.clear()
            self.preloaded_agents.clear()
            for state in self.panel_states:
                state.load_error = None
            self._preload_agents()

        self.status_text.set_text(description)
        self.figure.canvas.draw_idle()

    def _rotate_task(self, _event) -> None:
        self._transform_task("rotate")

    def _flip_task(self, _event) -> None:
        self._transform_task("flip")

    def _invert_task(self, _event) -> None:
        self._transform_task("invert")

    def _preload_agents(self) -> None:
        self.status_text.set_text(
            "Loading selected completed agents..."
        )
        self.figure.canvas.draw_idle()
        self._process_gui_events()
        for state in self.panel_states:
            if state.option is None:
                continue
            self._set_panel_title(state, "Loading")
            self._process_gui_events()
            environment = MazeEnv.from_arrays(
                self.maze.copy(),
                self.start,
                self.goal,
                max_steps=self.args.max_steps,
            )
            try:
                self.preloaded_agents[state.option.name] = self._load_agent(
                    state.option,
                    environment,
                )
            except Exception as error:
                state.load_error = str(error)
                self._show_load_error(state)
                continue
            state.load_error = None
            self._set_panel_title(state, "Ready")
        self.status_text.set_text(
            ""
        )
        self.figure.canvas.draw_idle()

    def _start_inference_record(self) -> None:
        optimal_steps = shortest_path_length(
            self.maze,
            self.start,
            self.goal,
        )
        task_key = self._task_key(
            self.maze,
            self.start,
            self.goal,
        )
        self.current_run_record = {
            "schema_version": 2,
            "run_id": uuid4().hex,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "task_key": task_key,
            "maze": {
                "height": int(self.args.height),
                "width": int(self.args.width),
                "layout": self.maze.astype(int).tolist(),
                "start": list(self.start),
                "goal": list(self.goal),
                "optimal_steps": (
                    None if optimal_steps is None else int(optimal_steps)
                ),
            },
            "agents": {
                "failed": [],
                "reserved": [
                    state.algorithm
                    for state in self.panel_states
                    if state.option is None
                ],
            },
        }

    @staticmethod
    def _task_key(
        layout: np.ndarray,
        start: tuple[int, int],
        goal: tuple[int, int],
    ) -> str:
        start, goal = sorted((tuple(start), tuple(goal)))
        task = {
            "layout": layout.astype(int).tolist(),
            "start": list(start),
            "goal": list(goal),
        }
        encoded = json.dumps(
            task,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def _load_recorded_failure_keys(self) -> set[str]:
        if not self.failure_log_path.exists():
            return set()
        keys = set()
        try:
            lines = self.failure_log_path.read_text(
                encoding="utf-8"
            ).splitlines()
        except OSError:
            return keys
        for line in lines:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            maze = record.get("maze", {})
            layout = maze.get("layout")
            start = maze.get("start")
            goal = maze.get("goal")
            if layout is not None and start is not None and goal is not None:
                task_key = self._task_key(
                    np.asarray(layout, dtype=np.uint8),
                    tuple(start),
                    tuple(goal),
                )
            else:
                task_key = record.get("task_key")
            if task_key is None:
                continue
            for agent in record.get("agents", {}).get("failed", []):
                algorithm = agent.get("algorithm")
                version = agent.get("version")
                if algorithm and version:
                    keys.add(f"{task_key}:{algorithm}:{version}")
        return keys

    def _agent_record(self, state: MazeRunState) -> dict:
        option = state.option
        if option is None:
            raise ValueError("Cannot record an unavailable agent.")
        return {
            "algorithm": option.algorithm,
            "version": option.version,
            "checkpoint": str(option.checkpoint),
            "dataset": option.dataset_name,
            "phase": option.phase,
            "model_variant": option.model_variant,
            "run_id": option.run_id,
            "parent_checkpoint": option.parent_checkpoint,
        }

    def _record_panel_outcome(
        self,
        state: MazeRunState,
        result: str,
        *,
        stage: str = "rollout",
    ) -> None:
        if self.current_run_record is None or state.option is None:
            return
        agent_record = self._agent_record(state)
        agent_record.update(
            {
                "stage": stage,
                "result": result,
                "steps": len(state.rollout_actions),
            }
        )
        if result != "success":
            self.current_run_record["agents"]["failed"].append(
                agent_record
            )

    def _persist_inference_record(self, status: str) -> None:
        if self.current_run_record is None:
            return
        record = {
            **self.current_run_record,
            "status": status,
            "finished_at": datetime.now(timezone.utc).isoformat(),
        }
        task_key = record["task_key"]
        new_failures = []
        for failure in record["agents"]["failed"]:
            failure_key = (
                f"{task_key}:{failure['algorithm']}:{failure['version']}"
            )
            if failure_key in self.recorded_failure_keys:
                continue
            new_failures.append(failure)
            self.recorded_failure_keys.add(failure_key)
        record["agents"]["failed"] = new_failures
        if not new_failures:
            self.current_run_record = None
            return
        try:
            self.failure_log_path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )
            with self.failure_log_path.open(
                "a",
                encoding="utf-8",
            ) as output:
                json.dump(record, output, sort_keys=True)
                output.write("\n")
        except OSError as error:
            self.status_text.set_text(
                f"Could not write inference record: {error}"
            )
            self.figure.canvas.draw_idle()
            return
        self.current_run_record = None

    def _blank_grid(self) -> np.ndarray:
        return np.ones((*self.maze.shape, 3), dtype=float)

    def _render_grid(
        self,
        layout: np.ndarray,
        start: tuple[int, int],
        goal: tuple[int, int],
        agent_position: tuple[int, int] | None,
    ) -> np.ndarray:
        grid = np.ones((*layout.shape, 3), dtype=float)
        grid[layout == 1] = (0.05, 0.05, 0.05)
        grid[start] = (0.20, 0.75, 0.30)
        grid[goal] = (0.95, 0.25, 0.20)
        if agent_position is not None:
            grid[agent_position] = (0.20, 0.40, 0.95)
        if agent_position == goal:
            grid[goal] = (0.55, 0.20, 0.85)
        return grid

    def _install_grid_axis(
        self,
        axis,
        image_data: np.ndarray,
        title: str,
    ):
        image = axis.imshow(image_data, interpolation="none")
        self._configure_grid_axis(axis)
        axis.set_title(title, fontsize=10)
        return image

    def _initial_panel_title(
        self,
        algorithm: str,
        option: AvailableAgent | None,
    ) -> str:
        if option is None:
            return f"{algorithm.upper()} · reserved\nTraining not complete"
        generation = option.version
        return f"{algorithm.upper()} · {generation}\nReady"

    def _set_panel_title(
        self,
        state: MazeRunState,
        status: str | None = None,
    ) -> None:
        if state.option is None:
            state.axis.set_title(
                f"{state.algorithm.upper()} · reserved\n"
                "Training not complete",
                fontsize=10,
            )
            return
        generation = state.option.version
        title = f"{state.algorithm.upper()} · {generation}"
        if status is not None:
            title += f"\n{status}"
        state.axis.set_title(title, fontsize=10)

    def _show_load_error(self, state: MazeRunState) -> None:
        self._set_panel_title(state, "Load failed")
        state.message_annotation = state.axis.text(
            0.5,
            0.5,
            state.load_error or "Agent could not be loaded.",
            transform=state.axis.transAxes,
            ha="center",
            va="center",
            fontsize=8,
            wrap=True,
        )

    def _set_mode(self, label: str) -> None:
        self.mode = label
        descriptions = {
            "Wall": "click to toggle obstacles; drag to paint or erase",
            "Start": "click one free cell to place the start",
            "Goal": "click one free cell to place the goal",
        }
        self.status_text.set_text(
            f"{label} mode: {descriptions[label]}."
        )
        self._wall_drag_active = False
        self._wall_drag_value = None
        self._last_wall_position = None
        self.figure.canvas.draw_idle()

    def _switch_to_wall_mode(self) -> None:
        self.mode_radio.set_active(0)

    def _load_recorded_task_from_input(self, _event) -> None:
        raw_row = self.row_textbox.text.strip()
        try:
            row = int(raw_row)
        except ValueError:
            self.status_text.set_text(
                f"Cannot load recorded task: {raw_row!r} is not a row number."
            )
            self.figure.canvas.draw_idle()
            return

        try:
            task = load_recorded_task(row, self.failure_log_path)
        except (FileNotFoundError, IndexError, OSError, ValueError) as error:
            self.status_text.set_text(f"Cannot load recorded task: {error}")
            self.figure.canvas.draw_idle()
            return

        if task.layout.shape != (self.args.height, self.args.width):
            self.status_text.set_text(
                "Cannot load recorded task: log row dimensions are "
                f"{task.layout.shape[0]}×{task.layout.shape[1]}, but the "
                f"editor is {self.args.height}×{self.args.width}."
            )
            self.figure.canvas.draw_idle()
            return

        self.maze = task.layout
        self.start = task.start
        self.goal = task.goal
        self._invalidate_runs()
        self._render_source()
        self.status_text.set_text(
            f"Loaded recorded task from log row {row}."
        )
        self.figure.canvas.draw_idle()

    def _load_random_task(self, split: str) -> None:
        try:
            task = load_random_v3_task(split)
        except (FileNotFoundError, ValueError) as error:
            self.status_text.set_text(
                f"Cannot load random task: {error}"
            )
            self.figure.canvas.draw_idle()
            return

        if task.layout.shape != (self.args.height, self.args.width):
            self.status_text.set_text(
                "Cannot load random task: v3 task dimensions are "
                f"{task.layout.shape[0]}×{task.layout.shape[1]}, but the "
                f"editor is {self.args.height}×{self.args.width}."
            )
            self.figure.canvas.draw_idle()
            return

        self.maze = task.layout
        self.start = task.start
        self.goal = task.goal
        self._invalidate_runs()
        self._render_source()
        self.status_text.set_text(
            f"Loaded random {split} task from "
            f"{task.source.name}."
        )
        self.figure.canvas.draw_idle()

    def _grid_position(self, event) -> tuple[int, int] | None:
        if event.inaxes is not self.source_axis:
            return None
        if event.xdata is None or event.ydata is None:
            return None

        row = int(round(event.ydata))
        col = int(round(event.xdata))
        if not (
            0 <= row < self.args.height
            and 0 <= col < self.args.width
        ):
            return None
        return row, col

    def _on_grid_click(self, event) -> None:
        if event.button != 1:
            return
        position = self._grid_position(event)
        if position is None:
            return

        self._wall_drag_active = (
            self.mode == "Wall"
            and position not in {self.start, self.goal}
        )
        self._wall_drag_value = None
        self._last_wall_position = position
        self._edit_invalidated_runs = False
        changed = False

        if self.mode == "Wall":
            if position not in {self.start, self.goal}:
                self._wall_drag_value = 1 - int(self.maze[position])
                self.maze[position] = self._wall_drag_value
                changed = True
        elif self.mode == "Start":
            if position != self.goal and self.maze[position] == 0:
                changed = self.start != position
                self.start = position
        elif self.mode == "Goal":
            if position != self.start and self.maze[position] == 0:
                changed = self.goal != position
                self.goal = position

        if changed:
            if self.mode in {"Start", "Goal"}:
                self._switch_to_wall_mode()
            self._invalidate_runs_for_edit()
            self._render_source()
            self.figure.canvas.draw_idle()

    def _on_grid_motion(self, event) -> None:
        if not self._wall_drag_active or self.mode != "Wall":
            return
        position = self._grid_position(event)
        if position is None:
            return
        previous = self._last_wall_position or position
        wall_value = self._wall_drag_value
        if wall_value is None:
            return
        changed = self._paint_wall_segment(
            previous,
            position,
            wall_value,
        )
        self._last_wall_position = position
        if changed:
            self._invalidate_runs_for_edit()
            self._render_source()
            self.figure.canvas.draw_idle()

    def _on_grid_release(self, _event) -> None:
        self._wall_drag_active = False
        self._wall_drag_value = None
        self._last_wall_position = None
        self._edit_invalidated_runs = False

    def _paint_wall_segment(
        self,
        start: tuple[int, int],
        end: tuple[int, int],
        wall_value: int = 1,
    ) -> bool:
        changed = False
        steps = max(
            abs(end[0] - start[0]),
            abs(end[1] - start[1]),
        )
        for index in range(steps + 1):
            fraction = 0 if steps == 0 else index / steps
            row = int(round(start[0] + fraction * (end[0] - start[0])))
            column = int(
                round(start[1] + fraction * (end[1] - start[1]))
            )
            position = (row, column)
            if position in {self.start, self.goal}:
                continue
            if self.maze[position] != wall_value:
                self.maze[position] = wall_value
                changed = True
        return changed

    def _render_source(self) -> None:
        self.source_image.set_data(
            self._render_grid(
                self.maze,
                self.start,
                self.goal,
                None,
            )
        )
        self.source_axis.set_title(
            self._source_title(),
            fontsize=10,
        )

    def _clear_face_annotation(self, state: MazeRunState) -> None:
        if state.face_annotation is not None:
            state.face_annotation.remove()
            state.face_annotation = None
        if state.message_annotation is not None:
            state.message_annotation.remove()
            state.message_annotation = None
        value_annotations = getattr(state, "value_annotations", [])
        for annotation in value_annotations:
            annotation.remove()
        if hasattr(state, "value_annotations"):
            state.value_annotations.clear()

    def _infer_current_action(
        self,
        state: MazeRunState,
    ) -> tuple[int, np.ndarray]:
        if state.current_observation is None or state.agent is None:
            raise ValueError("Cannot infer without a current observation.")

        observation_tensor = torch.as_tensor(
            state.current_observation,
            dtype=torch.float32,
            device=state.agent.device,
        ).unsqueeze(0)
        with torch.inference_mode():
            if state.algorithm == "dqn":
                scores = state.agent.online_network(observation_tensor)
            elif state.algorithm in {"grpo", "reinforce"}:
                scores = state.agent.policy(observation_tensor)
            elif state.algorithm in {"a2c", "ppo"}:
                scores, _value = state.agent.network(observation_tensor)
            else:
                raise ValueError(
                    f"Value visualization does not support {state.algorithm}."
                )

        action = int(scores.argmax(dim=1).item())
        action_values = scores.squeeze(0).detach().cpu().numpy()
        return action, action_values

    def _render_current_value_grid(
        self,
        state: MazeRunState,
    ) -> np.ndarray:
        grid = self._render_grid(
            state.layout,
            state.start,
            state.goal,
            state.agent_position,
        )
        if state.current_action_values is None:
            return grid

        if state.value_position is None:
            return grid
        current_row, current_column = state.value_position
        for action in range(len(state.current_action_values)):
            delta_column, delta_row = ACTION_DELTAS[action]
            row = current_row + delta_row
            column = current_column + delta_column
            if not (
                0 <= row < state.layout.shape[0]
                and 0 <= column < state.layout.shape[1]
            ):
                continue
            if state.layout[row, column] == 1:
                continue
            grid[row, column] = VALUE_HIGHLIGHT
        return grid

    @staticmethod
    def _action_ranks(action_values: np.ndarray) -> np.ndarray:
        order = np.argsort(-action_values, kind="stable")
        ranks = np.empty(len(action_values), dtype=int)
        ranks[order] = np.arange(1, len(action_values) + 1)
        return ranks

    def _render_panel(self, state: MazeRunState) -> None:
        self._clear_face_annotation(state)
        if state.layout is None or state.start is None or state.goal is None:
            state.image.set_data(self._blank_grid())
            state.axis.set_xlabel("")
            return
        value_mode = (
            getattr(self.args, "value", False)
            and state.current_action_values is not None
            and state.value_position is not None
        )
        if value_mode:
            grid = self._render_current_value_grid(state)
            action_values = state.current_action_values
            current_row, current_column = state.value_position
            best_action = int(action_values.argmax())
            action_ranks = self._action_ranks(action_values)
            delta_column, delta_row = ACTION_DELTAS[best_action]
            state.value_annotations.append(
                state.axis.annotate(
                    "",
                    xy=(
                        current_column + 0.36 * delta_column,
                        current_row + 0.36 * delta_row,
                    ),
                    xytext=(
                        current_column + 0.08 * delta_column,
                        current_row + 0.08 * delta_row,
                    ),
                    arrowprops={
                        "arrowstyle": "-|>",
                        "color": "#d62728",
                        "linewidth": 2.2,
                        "mutation_scale": 9,
                        "shrinkA": 0,
                        "shrinkB": 0,
                    },
                    zorder=5,
                )
            )
            for action in range(len(action_values)):
                delta_column, delta_row = ACTION_DELTAS[action]
                row = current_row + delta_row
                column = current_column + delta_column
                if not (
                    0 <= row < state.layout.shape[0]
                    and 0 <= column < state.layout.shape[1]
                ):
                    continue
                if state.layout[row, column] == 1:
                    continue
                state.value_annotations.append(
                    state.axis.text(
                        column,
                        row,
                        str(int(action_ranks[action])),
                        ha="center",
                        va="center",
                        color="black",
                        fontsize=8,
                        fontweight="bold",
                        zorder=6,
                    )
                )
            state.axis.set_xlabel(
                f"Best direction: {ACTION_LABELS[best_action]} (rank 1)",
                fontsize=8,
            )
        else:
            grid = self._render_grid(
                state.layout,
                state.start,
                state.goal,
                state.agent_position,
            )
            state.axis.set_xlabel("")
        state.image.set_data(grid)
        if state.outcome_face is not None and state.agent_position is not None:
            row, column = state.agent_position
            state.face_annotation = state.axis.text(
                column,
                row,
                state.outcome_face,
                fontsize=24,
                ha="center",
                va="center",
                zorder=5,
                bbox={
                    "facecolor": "white",
                    "edgecolor": "none",
                    "alpha": 0.75,
                },
            )

    def _reset_panel(self, state: MazeRunState) -> None:
        self._clear_face_annotation(state)
        state.layout = None
        state.environment = None
        state.agent = None
        state.start = None
        state.goal = None
        state.agent_position = None
        state.current_observation = None
        state.current_action_values = None
        state.value_position = None
        state.rollout_positions.clear()
        state.rollout_actions.clear()
        state.rollout_info.clear()
        state.visited_positions.clear()
        state.outcome_face = None
        self._render_panel(state)
        if state.load_error is None:
            self._set_panel_title(state)
        else:
            self._show_load_error(state)

    def _stop_inference(self) -> None:
        if self.inference_timer is not None:
            self.inference_timer.stop()
            self.inference_timer = None

    def _invalidate_runs(self) -> None:
        if self.current_run_record is not None:
            self._persist_inference_record("interrupted")
        self._stop_inference()
        for state in self.panel_states:
            self._reset_panel(state)

    def _invalidate_runs_for_edit(self) -> None:
        if self._edit_invalidated_runs:
            return
        self._invalidate_runs()
        self._edit_invalidated_runs = True

    def _clear_walls(self, _event) -> None:
        self.maze.fill(0)
        self._invalidate_runs()
        self._render_source()
        self.status_text.set_text(
            "Wall mode: click to toggle; drag to paint or erase walls."
        )
        self.figure.canvas.draw_idle()

    def _fill_walls(self, _event) -> None:
        self.maze.fill(1)
        self.maze[self.start] = 0
        self.maze[self.goal] = 0
        self._invalidate_runs()
        self._render_source()
        self.status_text.set_text(
            "Filled all editable cells with walls; start and goal remain open."
        )
        self.figure.canvas.draw_idle()

    def _reset_run(self, _event=None) -> None:
        self._invalidate_runs()
        self.status_text.set_text("")
        self.figure.canvas.draw_idle()

    def _run_inference(self, _event) -> None:
        path_length = shortest_path_length(
            self.maze,
            self.start,
            self.goal,
        )
        if path_length is None:
            self.status_text.set_text(
                "Cannot run: start and goal are not connected."
            )
            self.figure.canvas.draw_idle()
            return

        self._invalidate_runs()
        self._start_inference_record()
        self.status_text.set_text(
            "Starting inference in the available agent panels..."
        )
        self.figure.canvas.draw_idle()
        self._process_gui_events()

        active_runs = 0
        for state in self.panel_states:
            if state.option is None:
                continue
            state.layout = self.maze.copy()
            state.start = self.start
            state.goal = self.goal
            state.environment = MazeEnv.from_arrays(
                state.layout,
                state.start,
                state.goal,
                max_steps=self.args.max_steps,
            )
            self._set_panel_title(state, "Starting")
            self._render_panel(state)
            if state.load_error is not None:
                self._show_load_error(state)
                self._record_panel_outcome(
                    state,
                    state.load_error,
                    stage="load",
                )
                continue
            state.agent = self.preloaded_agents.get(state.option.name)
            if state.agent is None:
                state.load_error = "Agent was not preloaded."
                self._show_load_error(state)
                self._record_panel_outcome(
                    state,
                    state.load_error,
                    stage="load",
                )
                continue

            observation, _ = state.environment.reset()
            state.current_observation = observation
            state.agent_position = state.environment.agent_position
            state.rollout_positions = [state.agent_position]
            state.visited_positions = {state.agent_position: 1}
            self._set_panel_title(state, "Running")
            self._render_panel(state)
            active_runs += 1

        self.status_text.set_text(
            ""
        )
        self._process_gui_events()
        if active_runs == 0:
            self.status_text.set_text(
                "No completed target agents are available yet."
            )
            self._persist_inference_record("completed")
            self.figure.canvas.draw_idle()
            return

        self.inference_timer = self.figure.canvas.new_timer(
            interval=self._animation_interval()
        )
        self.inference_timer.add_callback(self._advance_inference)
        self.inference_timer.start()
        self.figure.canvas.draw_idle()

    def _advance_inference(self) -> None:
        active_runs = 0
        for state in self.panel_states:
            if state.current_observation is None:
                continue
            active_runs += 1
            self._advance_panel(state)
        if active_runs == 0 or not any(
            state.current_observation is not None
            for state in self.panel_states
        ):
            self._stop_inference()
            self._persist_inference_record("completed")
            self.status_text.set_text("")
        self.figure.canvas.draw_idle()

    def _minimum_animation_interval(self) -> int:
        return VALUE_FRAME_INTERVAL_MS

    def _animation_interval(self) -> int:
        interval = self.args.interval
        slider = getattr(self, "animation_slider", None)
        if getattr(self.args, "value", False) and slider is not None:
            interval = int(round(slider.val))
        if getattr(self.args, "value", False):
            return max(interval, VALUE_FRAME_INTERVAL_MS)
        return interval

    def _on_animation_speed_changed(self, value: float) -> None:
        interval = max(
            int(round(value)),
            self._minimum_animation_interval(),
        )
        if self.inference_timer is not None:
            self.inference_timer.setInterval(interval)
        self.figure.canvas.draw_idle()

    def _advance_panel(self, state: MazeRunState) -> None:
        if state.environment is None or state.agent is None:
            return
        try:
            if getattr(self.args, "value", False):
                action, action_values = self._infer_current_action(state)
                state.current_action_values = action_values
                state.value_position = state.agent_position
                self._render_panel(state)
            else:
                action = choose_greedy_action(
                    state.option.algorithm,
                    state.agent,
                    state.environment,
                    state.current_observation,
                )
            (
                state.current_observation,
                reward,
                terminated,
                truncated,
                info,
            ) = state.environment.step(action)
        except Exception as error:
            self._finish_panel(state, f"error: {error}")
            return

        state.agent_position = state.environment.agent_position
        state.current_action_values = None
        state.value_position = None
        state.rollout_actions.append(int(action))
        state.rollout_positions.append(state.environment.agent_position)
        state.rollout_info.append(
            {**info, "reward": float(reward)}
        )

        if terminated:
            self._finish_panel(state, "success")
            return
        if info["hit_wall"]:
            self._finish_panel(state, "wall collision")
            return
        if truncated:
            self._finish_panel(state, "step limit")
            return

        position = state.agent_position
        state.visited_positions[position] = (
            state.visited_positions.get(position, 0) + 1
        )
        if state.visited_positions[position] >= LOOP_REPEAT_LIMIT:
            state.rollout_info[-1]["looped"] = True
            self._finish_panel(state, "loop")
            return

        if not getattr(self.args, "value", False):
            self._render_panel(state)

    def _finish_panel(self, state: MazeRunState, result: str) -> None:
        state.current_observation = None
        state.current_action_values = None
        state.value_position = None
        state.outcome_face = "☺" if result == "success" else "☹"
        if state.rollout_info:
            state.rollout_info[-1]["failure_reason"] = (
                None if result == "success" else result
            )
        self._record_panel_outcome(state, result)
        self._render_panel(state)
        self._set_panel_title(
            state,
            f"{result} ({len(state.rollout_actions)} steps)",
        )

    def show(self) -> None:
        plt.show()


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    app = InteractiveMazeApp(args)
    app.show()


if __name__ == "__main__":
    main()
