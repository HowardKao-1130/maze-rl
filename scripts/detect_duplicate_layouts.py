"""Report exact, D4-equivalent, and near-duplicate dataset layouts."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Iterable

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for import_root in (REPO_ROOT, REPO_ROOT / "src"):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from maze_rl.maze.duplicate_detection import (
    LayoutRecord,
    detect_layout_matches,
    exact_d4_groups,
)
from maze_rl.maze.augmentation_dataset import load_failure_log


KNOWN_SPLITS = (
    "train.npz",
    "train_tune.npz",
    "validation.npz",
    "validation_tune.npz",
    "same_layout_new_goals.npz",
    "validation_natural.npz",
    "test.npz",
    "test_natural.npz",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Find exact, D4-equivalent, and near-duplicate maze layouts. "
            "Inputs are never modified."
        )
    )
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--dataset",
        type=Path,
        nargs="+",
        help="Dataset bundle directory or one or more .npz files.",
    )
    input_group.add_argument(
        "--failure-log",
        type=Path,
        help="Interactive Maze failure_runs.jsonl file.",
    )
    parser.add_argument(
        "--max-cell-differences",
        type=int,
        default=10,
        help="Maximum wall-grid cell differences for a near match (default: 10).",
    )
    parser.add_argument(
        "--probe-count",
        type=int,
        default=32,
        help="Sampled cells per signature used for near-match screening.",
    )
    parser.add_argument(
        "--max-start-displacement",
        type=int,
        default=1,
        help=(
            "Maximum Manhattan distance for an initial-position displacement "
            "(default: 1)."
        ),
    )
    parser.add_argument(
        "--exhaustive",
        action="store_true",
        help="Compare every layout pair; exact but expensive for large datasets.",
    )
    return parser.parse_args()


def _input_paths(inputs: Iterable[Path]) -> list[Path]:
    paths: list[Path] = []
    for input_path in inputs:
        if input_path.is_dir():
            known_paths = [
                input_path / name
                for name in KNOWN_SPLITS
                if (input_path / name).exists()
            ]
            paths.extend(known_paths or sorted(input_path.glob("*.npz")))
        elif input_path.suffix == ".npz":
            paths.append(input_path)
        else:
            raise SystemExit(
                f"Dataset input must be a directory or .npz file: {input_path}"
            )
    if not paths:
        raise SystemExit("No .npz dataset files were found.")
    return list(dict.fromkeys(paths))


def _load_records(paths: Iterable[Path]) -> list[LayoutRecord]:
    records: list[LayoutRecord] = []
    for path in paths:
        with np.load(path) as data:
            if "layouts" in data:
                layouts = data["layouts"]
            elif "mazes" in data:
                layouts = data["mazes"]
            else:
                raise SystemExit(
                    f"Dataset file has no layouts or mazes array: {path}"
                )
            if layouts.ndim != 3:
                raise SystemExit(
                    f"Expected a 3-D layout array in {path}; "
                    f"got shape {layouts.shape}."
                )
            seeds = data["seeds"] if "seeds" in data else None
            if seeds is not None and len(seeds) != len(layouts):
                raise SystemExit(
                    f"Seeds and layouts must have matching lengths: {path}"
                )
            for layout_index, layout in enumerate(layouts):
                if not np.all((layout == 0) | (layout == 1)):
                    raise SystemExit(
                        f"Layouts must contain only 0 and 1: {path}"
                    )
                seed = None if seeds is None else int(seeds[layout_index])
                records.append(
                    LayoutRecord(
                        source=str(path),
                        layout_index=layout_index,
                        layout=np.asarray(layout, dtype=np.uint8),
                        seed=seed,
                    )
                )
    return records


def _load_failure_log_records(path: Path) -> list[LayoutRecord]:
    return [
        LayoutRecord(
            source=str(path),
            layout_index=task.record_index,
            layout=np.asarray(task.task.layout, dtype=np.uint8),
            record_id=task.run_id,
            start=task.task.start,
            goal=task.task.goal,
        )
        for task in load_failure_log(path)
    ]


def _report(
    records: list[LayoutRecord],
    matches,
    *,
    max_cell_differences: int,
    probe_count: int,
    exhaustive: bool,
    paths: list[Path],
) -> dict[str, object]:
    groups = exact_d4_groups(records)
    return {
        "settings": {
            "max_cell_differences": max_cell_differences,
            "probe_count": probe_count,
            "exhaustive": exhaustive,
        },
        "files": [str(path) for path in paths],
        "layout_count": len(records),
        "exact_d4_groups": [
            {
                "members": [records[index].reference() for index in group],
            }
            for group in groups
        ],
        "matches": [match.as_dict(records) for match in matches],
        "summary": {
            "exact_pairs": sum(match.kind == "exact" for match in matches),
            "d4_pairs": sum(match.kind == "d4" for match in matches),
            "near_pairs": sum(match.kind == "near" for match in matches),
        },
    }


def _print_report(
    report: dict[str, object],
) -> None:
    summary = report["summary"]
    assert isinstance(summary, dict)
    print(f"Scanned {report['layout_count']} layouts from {len(report['files'])} files.")
    print(f"Exact-or-D4 groups: {len(report['exact_d4_groups'])}")
    print(
        "Pairs: "
        f"{summary['exact_pairs']} exact, "
        f"{summary['d4_pairs']} D4-equivalent, "
        f"{summary['near_pairs']} near."
    )
    d4_matches = [
        match
        for match in report["matches"]
        if match["kind"] == "d4"
    ]
    if d4_matches:
        affected_layouts = {
            (match["first"]["source"], match["first"]["layout_index"])
            for match in d4_matches
        }
        affected_layouts.update(
            (match["second"]["source"], match["second"]["layout_index"])
            for match in d4_matches
        )
        print(
            "ATTENTION: "
            f"{len(d4_matches)} non-identity D4-equivalent pairs across "
            f"{len(affected_layouts)} layouts; these may create redundant "
            "augmentation variants."
        )
    matches = sorted(
        report["matches"],
        key=lambda match: (
            {"d4": 0, "exact": 1, "near": 2}[match["kind"]],
            match["first"]["source"],
            match["first"]["layout_index"],
            match["second"]["layout_index"],
        ),
    )
    max_printed_matches = 1000
    for match in matches[:max_printed_matches]:
        first = match["first"]
        second = match["second"]
        first_label = (
            f"{Path(first['source']).name}[{first['layout_index']}]"
        )
        second_label = (
            f"{Path(second['source']).name}[{second['layout_index']}]"
        )
        print(
            f"{match['kind']:5} {first_label} <-> {second_label} "
            f"({match['cell_differences']} differing cells, "
            f"{match['transform']}"
            + (
                f", {match['task_relation']}"
                if "task_relation" in match
                else ""
            )
            + ")"
        )
    omitted = len(matches) - min(len(matches), max_printed_matches)
    if omitted:
        print(
            f"... {omitted} additional pairs omitted; "
            f"showing the first {max_printed_matches}."
        )


def main() -> None:
    args = parse_args()
    if args.max_cell_differences < 0:
        raise SystemExit("--max-cell-differences must be non-negative.")
    if args.probe_count <= 0:
        raise SystemExit("--probe-count must be positive.")
    if args.max_start_displacement < 0:
        raise SystemExit(
            "--max-start-displacement must be non-negative."
        )
    if args.failure_log is not None:
        paths = [args.failure_log]
        records = _load_failure_log_records(args.failure_log)
    else:
        paths = _input_paths(args.dataset)
        records = _load_records(paths)
    matches = detect_layout_matches(
        records,
        max_cell_differences=args.max_cell_differences,
        probe_count=args.probe_count,
        max_start_displacement=args.max_start_displacement,
        exhaustive=args.exhaustive,
    )
    report = _report(
        records,
        matches,
        max_cell_differences=args.max_cell_differences,
        probe_count=args.probe_count,
        exhaustive=args.exhaustive,
        paths=paths,
    )
    _print_report(report)


if __name__ == "__main__":
    main()
