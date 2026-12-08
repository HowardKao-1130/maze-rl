from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(
        0,
        str(REPO_ROOT),
    )

def q_video_path(
    algorithm: str,
    task_index: int,
    run_dir: Path,
) -> Path:
    task_name = f"task_{task_index:05d}"

    return (
        run_dir
        / "q_value_plots"
        / task_name
        / f"{task_name}_q_values.mp4"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Open a Q-value snapshot MP4."
    )

    parser.add_argument(
        "--algo",
        dest="algorithm",
        required=True,
    )
    parser.add_argument(
        "--task-index",
        type=int,
        required=True,
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Exact tabular training run directory.",
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=None,
        help=(
            "Explicit MP4 path. Overrides --algo, "
            "--task-index, and --run-dir."
        ),
    )

    return parser.parse_args()


def open_path(path: Path) -> None:
    if sys.platform == "darwin":
        subprocess.run(
            ["open", str(path)],
            check=True,
        )
        return

    if os.name == "nt":
        os.startfile(path)  # type: ignore[attr-defined]
        return

    subprocess.run(
        ["xdg-open", str(path)],
        check=True,
    )


def main() -> None:
    args = parse_args()
    if args.video is None and args.run_dir is None:
        raise SystemExit(
            "Pass --run-dir when --video is not provided."
        )
    path = (
        args.video
        if args.video is not None
        else q_video_path(
            algorithm=args.algorithm,
            task_index=args.task_index,
            run_dir=args.run_dir,
        )
    )

    if not path.exists():
        raise SystemExit(
            f"Q-value video not found: {path}"
        )

    open_path(path)


if __name__ == "__main__":
    main()
