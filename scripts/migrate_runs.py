"""Migrate pre-manifest training outputs into the canonical run layout.

This is a one-time data migration. Runtime tools intentionally do not inspect
the old layout; after migration every run is identified by ``run.json``.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
from typing import Any, Iterable

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_layout import (
    FINETUNING_PHASE,
    TRAINING_PHASE,
    model_variant_name,
    run_parent_directory,
    slugify_run_name,
    write_run_manifest,
)


TABULAR_ALGORITHMS = {"mc", "sarsa", "q_learning", "dyna_q"}
NEURAL_ALGORITHMS = {"dqn", "reinforce", "a2c", "ppo", "grpo"}
PHASES = {TRAINING_PHASE, FINETUNING_PHASE}
ARTIFACT_MARKERS = {
    "checkpoint.pkl",
    "checkpoint.pt",
    "best_checkpoint.pt",
    "metrics.csv",
    "training_summary.json",
    "training_state.pt",
}


@dataclass(frozen=True)
class MigrationPlan:
    source_dir: Path
    destination_dir: Path
    manifest: dict[str, Any]


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read JSON metadata: {path}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _training_summary(source_dir: Path) -> dict[str, Any]:
    path = source_dir / "training_summary.json"
    return _read_json(path) if path.is_file() else {}


def _status(summary: dict[str, Any]) -> str:
    if not summary:
        # Legacy tabular runs did not write a summary. Their checkpoint is
        # the completion marker available to this migration.
        return "completed"
    status = summary.get("status")
    if status in {"completed", "early_stopped", "running", "interrupted"}:
        return str(status)
    if summary.get("stopped_early") is True:
        return "early_stopped"

    completed = summary.get(
        "task_selection_passes_completed",
        summary.get("dataset_epochs_completed"),
    )
    requested = summary.get(
        "task_selection_passes_requested",
        summary.get("dataset_epochs_requested"),
    )
    if (
        isinstance(completed, (int, float))
        and isinstance(requested, (int, float))
        and completed >= requested
    ):
        return "completed"
    return "running"


def _source_algorithm(source_dir: Path) -> str:
    algorithm = source_dir.name
    if algorithm not in TABULAR_ALGORITHMS | NEURAL_ALGORITHMS:
        raise ValueError(f"Unsupported legacy algorithm directory: {source_dir}")
    return algorithm


def _source_phase_and_dataset(
    source_dir: Path,
    *,
    backend_root: Path,
    tabular_dataset_name: str | None,
) -> tuple[str, str]:
    relative = source_dir.relative_to(backend_root)
    parts = relative.parts

    if backend_root.name == "dnn":
        if len(parts) != 3 or parts[1] not in PHASES:
            raise ValueError(f"Unexpected legacy DNN run path: {source_dir}")
        return parts[1], parts[0]

    if backend_root.name == "tabular":
        if len(parts) != 2 or parts[0] not in PHASES:
            raise ValueError(f"Unexpected legacy tabular run path: {source_dir}")
        if not tabular_dataset_name:
            raise ValueError(
                "Legacy tabular runs have no dataset identity. Pass "
                "--tabular-dataset-name to migrate them."
            )
        return parts[0], tabular_dataset_name

    raise ValueError(f"Unsupported backend root: {backend_root}")


def _model_configuration(
    algorithm: str,
    summary: dict[str, Any],
) -> tuple[str, int, str]:
    if algorithm in TABULAR_ALGORITHMS:
        return "tabular", 0, "tabular"

    architecture = str(summary.get("network_architecture", "baseline"))
    residual_layers = int(summary.get("residual_layers", 2))
    return (
        architecture,
        residual_layers,
        model_variant_name(algorithm, architecture, residual_layers),
    )


def _has_artifacts(path: Path) -> bool:
    return any((path / marker).is_file() for marker in ARTIFACT_MARKERS)


def discover_legacy_run_directories(
    runs_root: Path,
) -> list[tuple[Path, Path]]:
    """Return ``(backend_root, legacy_run_dir)`` pairs only."""
    candidates: list[tuple[Path, Path]] = []
    dnn_root = runs_root / "dnn"
    if dnn_root.is_dir():
        for dataset_dir in sorted(dnn_root.iterdir()):
            for phase in sorted(PHASES):
                phase_dir = dataset_dir / phase
                if not phase_dir.is_dir():
                    continue
                for algorithm_dir in sorted(phase_dir.iterdir()):
                    if (
                        algorithm_dir.is_dir()
                        and algorithm_dir.name in NEURAL_ALGORITHMS
                        and _has_artifacts(algorithm_dir)
                    ):
                        candidates.append((dnn_root, algorithm_dir))

    tabular_root = runs_root / "tabular"
    if tabular_root.is_dir():
        for phase in sorted(PHASES):
            phase_dir = tabular_root / phase
            if not phase_dir.is_dir():
                continue
            for algorithm_dir in sorted(phase_dir.iterdir()):
                if (
                    algorithm_dir.is_dir()
                    and algorithm_dir.name in TABULAR_ALGORITHMS
                    and _has_artifacts(algorithm_dir)
                ):
                    candidates.append((tabular_root, algorithm_dir))

    return candidates


def _destination_directory(
    parent: Path,
    source_dir: Path,
) -> Path:
    timestamp = datetime.fromtimestamp(
        source_dir.stat().st_mtime,
        tz=timezone.utc,
    ).strftime("%Y%m%d-%H%M%S")
    label = slugify_run_name(f"migrated-{source_dir.name}")
    base = parent / f"run-{timestamp}-migrated__{label}"
    destination = base
    suffix = 2
    while destination.exists():
        destination = parent / f"{base.name}-{suffix}"
        suffix += 1
    return destination


def plan_migration(
    runs_root: Path,
    *,
    tabular_dataset_name: str | None = None,
) -> list[MigrationPlan]:
    plans = []
    for backend_root, source_dir in discover_legacy_run_directories(runs_root):
        algorithm = _source_algorithm(source_dir)
        legacy_phase, dataset_name = _source_phase_and_dataset(
            source_dir,
            backend_root=backend_root,
            tabular_dataset_name=tabular_dataset_name,
        )
        summary = _training_summary(source_dir)
        phase = (
            FINETUNING_PHASE
            if summary.get("initial_checkpoint")
            else legacy_phase
        )
        architecture, residual_layers, variant = _model_configuration(
            algorithm,
            summary,
        )
        destination_parent = run_parent_directory(
            runs_root=backend_root,
            dataset_name=dataset_name,
            phase=phase,
            algorithm=algorithm,
            model_variant=variant,
        )
        destination = _destination_directory(destination_parent, source_dir)
        plans.append(
            MigrationPlan(
                source_dir=source_dir,
                destination_dir=destination,
                manifest={
                    "schema_version": 1,
                    "run_id": destination.name,
                    "run_name": f"migrated-{source_dir.name}",
                    "phase": phase,
                    "dataset": {
                        "name": dataset_name,
                        "path": None,
                    },
                    "algorithm": algorithm,
                    "model_variant": variant,
                    "network_architecture": architecture,
                    "residual_layers": residual_layers,
                    "initialization": (
                        {
                            "mode": "checkpoint",
                            "parent_checkpoint": summary[
                                "initial_checkpoint"
                            ],
                        }
                        if summary.get("initial_checkpoint")
                        else {"mode": "unknown", "parent_checkpoint": None}
                    ),
                    "status": _status(summary),
                    "migration": {
                        "source_path": str(source_dir),
                        "source_summary": (
                            str(source_dir / "training_summary.json")
                            if (source_dir / "training_summary.json").is_file()
                            else None
                        ),
                    },
                },
            )
        )
    return plans


def apply_migration(plans: Iterable[MigrationPlan]) -> None:
    for plan in plans:
        if plan.destination_dir.exists():
            raise FileExistsError(
                f"Migration destination already exists: {plan.destination_dir}"
            )
        staging_dir = plan.source_dir.with_name(
            f".{plan.source_dir.name}.migration"
        )
        if staging_dir.exists():
            raise FileExistsError(
                f"Migration staging directory already exists: {staging_dir}"
            )
        # The canonical destination is nested below the old algorithm
        # directory, so stage the old directory outside that destination
        # before moving its contents.
        plan.source_dir.rename(staging_dir)
        plan.destination_dir.mkdir(parents=True)
        for child in staging_dir.iterdir():
            shutil.move(str(child), str(plan.destination_dir / child.name))
        write_run_manifest(plan.destination_dir, plan.manifest)
        staging_dir.rmdir()


def refresh_migrated_manifests(runs_root: Path) -> int:
    """Repair completion status for already-migrated summary-less runs."""
    refreshed = 0
    for manifest_path in runs_root.rglob("run.json"):
        run_dir = manifest_path.parent
        manifest = json.loads(manifest_path.read_text())
        if "migration" not in manifest or manifest.get("status") != "running":
            continue
        algorithm = manifest.get("algorithm")
        checkpoint_name = (
            "checkpoint.pkl"
            if algorithm in TABULAR_ALGORITHMS
            else "best_checkpoint.pt"
        )
        if not (run_dir / checkpoint_name).is_file():
            continue
        manifest["status"] = "completed"
        write_run_manifest(run_dir, manifest)
        refreshed += 1
    return refreshed


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Migrate legacy training directories into manifest-backed "
            "dataset/phase/algorithm/model-variant/run directories."
        )
    )
    parser.add_argument(
        "--runs-root",
        type=Path,
        default=Path("runs"),
        help="Root containing dnn/ and tabular/ run trees.",
    )
    parser.add_argument(
        "--tabular-dataset-name",
        help=(
            "Dataset identity to assign to old tabular runs, whose old "
            "layout did not record a dataset."
        ),
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Move artifacts and write manifests; otherwise print a plan only.",
    )
    parser.add_argument(
        "--refresh-migrated-manifests",
        action="store_true",
        help="Repair completion status in manifests created by this migration.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.refresh_migrated_manifests:
        count = refresh_migrated_manifests(args.runs_root)
        print(f"Refreshed {count} migrated manifest(s).")
        return 0

    plans = plan_migration(
        args.runs_root,
        tabular_dataset_name=args.tabular_dataset_name,
    )
    if not plans:
        print("No legacy run directories found.")
        return 0

    for plan in plans:
        print(f"{plan.source_dir} -> {plan.destination_dir}")

    if args.apply:
        apply_migration(plans)
        print(f"Migrated {len(plans)} run(s).")
    else:
        print("Dry run only. Re-run with --apply to move these artifacts.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
