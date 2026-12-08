from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(
        0,
        str(REPO_ROOT),
    )

from maze_rl.training.plots import (
    plot_task_training_metrics,
    plot_training_metrics,
    write_task_training_metrics_html,
)
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot aggregate training metrics."
    )

    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help=(
            "Exact manifest-backed run directory. When supplied, the "
            "metrics and plot outputs default inside this directory."
        ),
    )

    parser.add_argument(
        "--metrics",
        type=Path,
        default=None,
        help="Explicit metrics.csv path; otherwise derived from --run-dir.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--rolling-window",
        type=int,
        default=0,
        help=(
            "Number of training points used for rolling means. "
            "Use 0 to disable rolling means."
        ),
    )

    parser.add_argument(
        "--task-output",
        type=Path,
        default=None,
        help="Per-task training plot path.",
    )

    parser.add_argument(
        "--task-html-output",
        type=Path,
        default=None,
        help="Interactive per-task training plot path.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.metrics is None and args.run_dir is None:
        raise SystemExit("Pass --run-dir or --metrics.")

    run_dir = args.run_dir
    metrics_path = (
        args.metrics
        if args.metrics is not None
        else run_dir / "metrics.csv"
    )
    output_path = args.output or metrics_path.parent / "training_metrics.png"
    task_output_path = (
        args.task_output
        or metrics_path.parent / "task_training_metrics.png"
    )
    task_html_output_path = (
        args.task_html_output
        or metrics_path.parent / "task_training_metrics.html"
    )

    plot_training_metrics(
        metrics_path=metrics_path,
        output_path=output_path,
        rolling_window=args.rolling_window,
    )

    print(f"Saved plot to {output_path}")

    plot_task_training_metrics(
        metrics_path=metrics_path,
        output_path=task_output_path,
    )

    print(f"Saved task plot to {task_output_path}")

    write_task_training_metrics_html(
        metrics_path=metrics_path,
        output_path=task_html_output_path,
    )

    print(
        f"Saved interactive task plot to {task_html_output_path}"
    )


if __name__ == "__main__":
    main()
