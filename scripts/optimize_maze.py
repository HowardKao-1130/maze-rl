"""Optimize or construct one exact induced-path maze task with CP-SAT."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Iterable

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
for import_root in (REPO_ROOT, SRC_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from maze_rl.maze.difficulty import opposing_fraction, opposing_steps
from maze_rl.maze.optimization_bounds import certified_induced_path_bounds


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Optimize or construct one maze whose open cells form an "
            "induced start-to-goal path."
        )
    )
    parser.add_argument(
        "--mode",
        choices=("maximize-steps", "maximize-opposing", "exact"),
        required=True,
        help=(
            "Optimize shortest-path steps, optimize opposing steps, or "
            "solve an exact path-length/opposing-step target."
        ),
    )
    parser.add_argument("--height", type=int, default=11)
    parser.add_argument("--width", type=int, default=11)
    parser.add_argument(
        "--path-length",
        type=int,
        help="Exact shortest-path length for --mode exact.",
    )
    parser.add_argument(
        "--opposing-steps",
        type=int,
        help="Exact opposing-step count for --mode exact.",
    )
    parser.add_argument(
        "--max-path-cells",
        type=int,
        help=(
            "Optional upper bound on selected path cells. This can tighten "
            "optimization when an independently known bound is available."
        ),
    )
    parser.add_argument(
        "--time-limit",
        type=float,
        default=60.0,
        help="CP-SAT time limit in seconds.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help=(
            "CP-SAT workers. Use 1 with a fixed seed for the most "
            "reproducible search."
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--randomize-search",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable CP-SAT randomized search heuristics.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional .npz output path; metadata is written beside it.",
    )
    parser.add_argument(
        "--no-ascii",
        action="store_true",
        help="Do not print the generated maze as ASCII.",
    )
    args = parser.parse_args()

    if args.height <= 0 or args.width <= 0:
        parser.error("--height and --width must be positive.")
    if args.height * args.width < 2:
        parser.error("The grid must contain at least two cells.")
    if args.time_limit <= 0:
        parser.error("--time-limit must be positive.")
    if args.workers <= 0:
        parser.error("--workers must be positive.")
    if args.max_path_cells is not None and not (
        2 <= args.max_path_cells <= args.height * args.width
    ):
        parser.error(
            "--max-path-cells must be between 2 and height*width."
        )

    if args.mode == "exact":
        if args.path_length is None or args.opposing_steps is None:
            parser.error(
                "--mode exact requires --path-length and --opposing-steps."
            )
        if args.path_length <= 0:
            parser.error("--path-length must be positive.")
        if args.opposing_steps < 0:
            parser.error("--opposing-steps must be non-negative.")
        manhattan = args.path_length - 2 * args.opposing_steps
        maximum_distance = args.height + args.width - 2
        if manhattan < 1 or manhattan > maximum_distance:
            parser.error(
                "The requested target implies an invalid Manhattan distance: "
                f"{manhattan}."
            )
        if args.max_path_cells is not None and (
            args.path_length + 1 > args.max_path_cells
        ):
            parser.error(
                "--max-path-cells is smaller than the exact path cell count."
            )
        certified_bounds = certified_induced_path_bounds(
            args.height,
            args.width,
        )
        if certified_bounds is not None:
            requested_objective = (
                args.path_length + 2 + 2 * args.opposing_steps
            )
            if requested_objective > certified_bounds.maximum_joint_objective:
                parser.error(
                    "The requested target exceeds the certified joint "
                    "objective bound for this grid: "
                    f"{requested_objective} > "
                    f"{certified_bounds.maximum_joint_objective}."
                )
    return args


def _neighbors(index: int, height: int, width: int) -> Iterable[int]:
    row, column = divmod(index, width)
    for delta_row, delta_column in (
        (1, 0),
        (-1, 0),
        (0, 1),
        (0, -1),
    ):
        next_row = row + delta_row
        next_column = column + delta_column
        if 0 <= next_row < height and 0 <= next_column < width:
            yield next_row * width + next_column


def _build_model(args: argparse.Namespace):
    try:
        from ortools.sat.python import cp_model
    except ImportError as error:
        raise SystemExit(
            "This script requires OR-Tools. Install it with "
            "`pip install ortools` or `pip install -e '.[optimizer]'`."
        ) from error

    height, width = args.height, args.width
    cell_count = height * width
    dummy = cell_count
    model = cp_model.CpModel()
    selected = [
        model.NewBoolVar(f"selected_{index}")
        for index in range(cell_count)
    ]
    starts = [
        model.NewBoolVar(f"start_{index}")
        for index in range(cell_count)
    ]
    goals = [
        model.NewBoolVar(f"goal_{index}")
        for index in range(cell_count)
    ]
    circuit_arcs = []

    for index in range(cell_count):
        circuit_arcs.extend(
            (
                (index, index, selected[index].Not()),
                (dummy, index, starts[index]),
                (index, dummy, goals[index]),
            )
        )

    for index in range(cell_count):
        for neighbor in _neighbors(index, height, width):
            if neighbor <= index:
                continue
            forward = model.NewBoolVar(f"arc_{index}_{neighbor}")
            backward = model.NewBoolVar(f"arc_{neighbor}_{index}")
            circuit_arcs.extend(
                (
                    (index, neighbor, forward),
                    (neighbor, index, backward),
                )
            )
            selected_edge = forward + backward
            model.Add(selected_edge <= selected[index])
            model.Add(selected_edge <= selected[neighbor])
            model.Add(
                selected_edge >= selected[index] + selected[neighbor] - 1
            )

    model.AddCircuit(circuit_arcs)
    model.Add(sum(starts) == 1)
    model.Add(sum(goals) == 1)

    selected_count = sum(selected)
    if args.max_path_cells is not None:
        model.Add(selected_count <= args.max_path_cells)

    start_row = sum(
        (index // width) * starts[index] for index in range(cell_count)
    )
    goal_row = sum(
        (index // width) * goals[index] for index in range(cell_count)
    )
    start_column = sum(
        (index % width) * starts[index] for index in range(cell_count)
    )
    goal_column = sum(
        (index % width) * goals[index] for index in range(cell_count)
    )
    row_distance = model.NewIntVar(0, height - 1, "row_distance")
    column_distance = model.NewIntVar(0, width - 1, "column_distance")
    model.AddAbsEquality(row_distance, start_row - goal_row)
    model.AddAbsEquality(column_distance, start_column - goal_column)
    manhattan_distance = row_distance + column_distance

    if args.mode == "exact":
        model.Add(selected_count == args.path_length + 1)
        model.Add(
            manhattan_distance == args.path_length - 2 * args.opposing_steps
        )
    elif args.mode == "maximize-steps":
        model.Maximize(selected_count)
    else:
        model.Maximize(2 * selected_count - manhattan_distance)

    return model, selected, starts, goals, circuit_arcs, cp_model


def _ascii_maze(
    maze: np.ndarray,
    start: tuple[int, int],
    goal: tuple[int, int],
) -> str:
    lines = []
    for row in range(maze.shape[0]):
        characters = []
        for column in range(maze.shape[1]):
            position = (row, column)
            if position == start:
                characters.append("S")
            elif position == goal:
                characters.append("G")
            else:
                characters.append("#" if maze[position] else ".")
        lines.append("".join(characters))
    return "\n".join(lines)


def _solve(args: argparse.Namespace) -> int:
    model, selected, starts, goals, circuit_arcs, cp_model = _build_model(args)
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = args.time_limit
    solver.parameters.num_search_workers = args.workers
    solver.parameters.random_seed = args.seed
    solver.parameters.randomize_search = args.randomize_search

    status = solver.Solve(model)
    status_name = solver.StatusName(status)
    print(f"status: {status_name}")
    print(f"objective: {solver.ObjectiveValue()}")
    print(f"best_bound: {solver.BestObjectiveBound()}")
    print(f"wall_seconds: {solver.WallTime():.3f}")

    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return 2

    selected_indices = [
        index for index, variable in enumerate(selected) if solver.Value(variable)
    ]
    start_index = next(
        index for index, variable in enumerate(starts) if solver.Value(variable)
    )
    goal_index = next(
        index for index, variable in enumerate(goals) if solver.Value(variable)
    )
    start = divmod(start_index, args.width)
    goal = divmod(goal_index, args.width)
    path_length = len(selected_indices) - 1
    opposing = opposing_steps(path_length, start, goal)
    fraction = opposing_fraction(opposing, path_length)

    maze = np.ones((args.height, args.width), dtype=np.uint8)
    for index in selected_indices:
        maze[divmod(index, args.width)] = 0

    successor = {
        source: target
        for source, target, literal in circuit_arcs
        if solver.Value(literal)
    }
    path = []
    current = args.height * args.width
    while True:
        current = successor[current]
        if current == args.height * args.width:
            break
        path.append(divmod(current, args.width))

    print(f"start: {start}")
    print(f"goal: {goal}")
    print(f"path_length: {path_length}")
    print(f"opposing_steps: {opposing}")
    print(f"opposing_fraction: {fraction:.8f}")
    print(f"selected_cells: {len(selected_indices)}")
    if not args.no_ascii:
        print("maze:")
        print(_ascii_maze(maze, start, goal))

    if args.output is not None:
        output = args.output
        if output.suffix != ".npz":
            output = output.with_suffix(".npz")
        output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            output,
            layouts=maze[None, ...],
            seeds=np.asarray([args.seed], dtype=np.int64),
            layout_indices=np.asarray([0], dtype=np.int64),
            starts=np.asarray([start], dtype=np.int64),
            goals=np.asarray([goal], dtype=np.int64),
            optimal_path_lengths=np.asarray([path_length], dtype=np.int64),
            opposing_steps=np.asarray([opposing], dtype=np.int64),
            opposing_fractions=np.asarray([fraction], dtype=np.float64),
            path=np.asarray(path, dtype=np.int64),
        )
        metadata = {
            "generator": "cp_sat_induced_path_optimizer",
            "mode": args.mode,
            "height": args.height,
            "width": args.width,
            "time_limit_seconds": args.time_limit,
            "workers": args.workers,
            "seed": args.seed,
            "randomize_search": args.randomize_search,
            "solver_status": status_name,
            "solver_objective": solver.ObjectiveValue(),
            "solver_best_bound": solver.BestObjectiveBound(),
            "start": list(start),
            "goal": list(goal),
            "optimal_path_length": path_length,
            "opposing_steps": opposing,
            "opposing_fraction": fraction,
        }
        metadata_path = output.with_suffix(".json")
        metadata_path.write_text(
            json.dumps(metadata, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"saved_npz: {output}")
        print(f"saved_metadata: {metadata_path}")
    return 0


def main() -> None:
    args = _parse_args()
    raise SystemExit(_solve(args))


if __name__ == "__main__":
    main()
