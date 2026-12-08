"""Repair migrated fine-tuning runs and reconcile orphaned legacy artifacts."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch

from scripts.run_layout import (
    FINETUNING_PHASE,
    TRAINING_PHASE,
    latest_complete_run,
    load_run_manifest,
    run_parent_directory,
    write_run_manifest,
)


COMPLETE_STATUSES = {"completed", "early_stopped"}
RUN_STATUSES = COMPLETE_STATUSES | {"running", "interrupted"}


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def training_status(summary: dict[str, Any]) -> str:
    status = summary.get("status")
    if status in RUN_STATUSES:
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


def find_parent_checkpoint(
    runs_root: Path,
    *,
    old_checkpoint: str,
    algorithm: str,
    model_variant: str,
) -> Path:
    old_path = Path(old_checkpoint)
    parts = old_path.parts
    try:
        dnn_index = parts.index("dnn")
        parent_dataset = parts[dnn_index + 1]
    except (ValueError, IndexError) as exc:
        raise ValueError(
            f"Cannot infer parent dataset from checkpoint path: {old_checkpoint}"
        ) from exc

    selected = latest_complete_run(
        runs_root / "dnn",
        dataset_name=parent_dataset,
        phase=TRAINING_PHASE,
        algorithm=algorithm,
        model_variant=model_variant,
    )
    if selected is None:
        raise FileNotFoundError(
            f"No complete canonical parent run found for {old_checkpoint}"
        )
    checkpoint = selected[2].resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    return checkpoint


def _load_state(path: Path) -> dict[str, Any]:
    state = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(state, dict):
        raise ValueError(f"Training state must contain an object: {path}")
    return state


def _save_state(path: Path, state: dict[str, Any]) -> None:
    temporary_path = path.with_suffix(path.suffix + ".repair-tmp")
    torch.save(state, temporary_path)
    temporary_path.replace(path)


def _update_summary(
    summary: dict[str, Any],
    *,
    target_dir: Path,
    parent_checkpoint: Path,
    phase: str,
) -> dict[str, Any]:
    updated = dict(summary)
    updated["phase"] = phase
    updated["initial_checkpoint"] = str(parent_checkpoint)
    for field, filename in (
        ("checkpoint_path", "checkpoint.pt"),
        ("training_state_path", "training_state.pt"),
        ("best_checkpoint_path", "best_checkpoint.pt"),
    ):
        if field in updated:
            updated[field] = str(target_dir / filename)
    return updated


def repair_run(
    run_dir: Path,
    *,
    runs_root: Path,
) -> tuple[Path, list[str]]:
    manifest = load_run_manifest(run_dir)
    if manifest.get("phase") != TRAINING_PHASE:
        raise ValueError(f"Expected a training-phase run: {run_dir}")

    dataset = (manifest.get("dataset") or {}).get("name")
    algorithm = manifest.get("algorithm")
    model_variant = manifest.get("model_variant")
    if not all(isinstance(value, str) for value in (dataset, algorithm, model_variant)):
        raise ValueError(f"Run manifest is missing identity fields: {run_dir}")

    summary_path = run_dir / "training_summary.json"
    summary = read_json(summary_path) if summary_path.is_file() else {}
    state_path = run_dir / "training_state.pt"
    top_level_state_path = run_dir.parents[1] / "training_state.pt"
    if not state_path.is_file() and top_level_state_path.is_file():
        state_path = top_level_state_path
    state = _load_state(state_path) if state_path.is_file() else {}
    metadata = state.get("metadata", {})
    old_checkpoint = (
        summary.get("initial_checkpoint")
        or metadata.get("initial_checkpoint")
    )
    if not isinstance(old_checkpoint, str) or not old_checkpoint:
        raise ValueError(f"No parent checkpoint recorded for {run_dir}")

    parent_checkpoint = find_parent_checkpoint(
        runs_root,
        old_checkpoint=old_checkpoint,
        algorithm=algorithm,
        model_variant=model_variant,
    )

    target_parent = run_parent_directory(
        runs_root=runs_root / "dnn",
        dataset_name=dataset,
        phase=FINETUNING_PHASE,
        algorithm=algorithm,
        model_variant=model_variant,
    )
    target_dir = target_parent / run_dir.name
    if target_dir.exists():
        raise FileExistsError(f"Repair destination already exists: {target_dir}")
    target_parent.mkdir(parents=True, exist_ok=True)
    run_dir.rename(target_dir)

    algorithm_dir = run_dir.parents[1]
    moved_orphans: list[str] = []
    for orphan in sorted(algorithm_dir.iterdir()):
        if not orphan.is_file():
            continue
        destination = target_dir / orphan.name
        if destination.exists():
            backup = target_dir / f"{orphan.name}.pre-repair"
            shutil.move(str(destination), str(backup))
        shutil.move(str(orphan), str(destination))
        moved_orphans.append(orphan.name)

    target_state_path = target_dir / "training_state.pt"
    if target_state_path.is_file():
        state = _load_state(target_state_path)
    elif state:
        target_state_path.parent.mkdir(parents=True, exist_ok=True)
    if state:
        state_metadata = state.setdefault("metadata", {})
        state_metadata["initial_checkpoint"] = str(parent_checkpoint)
        state_metadata["phase"] = FINETUNING_PHASE
        state_metadata["run_id"] = target_dir.name.split("__", 1)[0]
        _save_state(target_state_path, state)

    updated_summary = _update_summary(
        summary,
        target_dir=target_dir,
        parent_checkpoint=parent_checkpoint,
        phase=FINETUNING_PHASE,
    )
    if updated_summary:
        summary_path = target_dir / "training_summary.json"
        summary_path.write_text(json.dumps(updated_summary, indent=2) + "\n")

    manifest["phase"] = FINETUNING_PHASE
    manifest["initialization"] = {
        "mode": "checkpoint",
        "parent_checkpoint": str(parent_checkpoint),
    }
    manifest["status"] = training_status(updated_summary)
    manifest["repair"] = {
        "repaired_at": datetime.now(timezone.utc).isoformat(),
        "parent_checkpoint": str(parent_checkpoint),
        "moved_orphans": moved_orphans,
    }
    write_run_manifest(target_dir, manifest)
    return target_dir, moved_orphans


def refresh_finetuning_state_metadata(runs_root: Path) -> int:
    """Add current run identity fields to repaired serialized states."""
    refreshed = 0
    for manifest_path in (runs_root / "dnn").glob(
        "v4_*/finetuning/**/run.json"
    ):
        run_dir = manifest_path.parent
        manifest = load_run_manifest(run_dir)
        state_path = run_dir / "training_state.pt"
        initialization = manifest.get("initialization") or {}
        if (
            not state_path.is_file()
            or manifest.get("phase") != FINETUNING_PHASE
            or initialization.get("mode") != "checkpoint"
        ):
            continue
        state = _load_state(state_path)
        metadata = state.setdefault("metadata", {})
        metadata["phase"] = FINETUNING_PHASE
        metadata["run_id"] = run_dir.name.split("__", 1)[0]
        parent_checkpoint = initialization.get("parent_checkpoint")
        if isinstance(parent_checkpoint, str):
            metadata["initial_checkpoint"] = parent_checkpoint
        _save_state(state_path, state)
        refreshed += 1
    return refreshed


def discover_v4_training_runs(runs_root: Path) -> list[Path]:
    runs = []
    for manifest_path in (runs_root / "dnn").glob("v4_*/training/**/run.json"):
        run_dir = manifest_path.parent
        manifest = load_run_manifest(run_dir)
        if manifest.get("phase") == TRAINING_PHASE:
            runs.append(run_dir)
    return sorted(runs)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Move v4 fine-tuning runs to finetuning and reconcile orphans."
    )
    parser.add_argument("--runs-root", type=Path, default=Path("runs"))
    parser.add_argument("--apply", action="store_true")
    parser.add_argument(
        "--refresh-state-metadata",
        action="store_true",
        help="Update phase and run identity in repaired training states.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.refresh_state_metadata:
        count = refresh_finetuning_state_metadata(args.runs_root)
        print(f"Refreshed {count} fine-tuning state(s).")
        return 0

    runs = discover_v4_training_runs(args.runs_root)
    if not runs:
        print("No v4 training runs found.")
        return 0
    for run_dir in runs:
        print(run_dir)
    if not args.apply:
        print("Dry run only. Re-run with --apply to repair these runs.")
        return 0
    for run_dir in runs:
        target_dir, orphans = repair_run(run_dir, runs_root=args.runs_root)
        print(f"  -> {target_dir} (moved: {', '.join(orphans) or 'none'})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
