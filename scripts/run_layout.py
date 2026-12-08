"""Canonical training-run identities and filesystem layout.

Run directories are intentionally unique.  A training invocation creates a
new run unless it explicitly names an existing run for resume or overwrite.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import secrets
from typing import Any


RUN_MANIFEST_FILENAME = "run.json"
TRAINING_PHASE = "training"
FINETUNING_PHASE = "finetuning"


def slugify_run_name(name: str) -> str:
    slug = re.sub(
        r"[^A-Za-z0-9]+",
        "-",
        name.strip().lower(),
    ).strip("-")
    if not slug:
        raise ValueError(
            "Run name must contain at least one letter or digit."
        )
    return slug


def model_variant_name(
    algorithm: str,
    network_architecture: str,
    residual_layers: int,
) -> str:
    if algorithm in {"mc", "sarsa", "q_learning", "dyna_q"}:
        return "tabular"

    if network_architecture == "baseline":
        return "cnn-baseline"

    return f"cnn-{network_architecture}-l{residual_layers}"


def run_parent_directory(
    *,
    runs_root: Path,
    dataset_name: str,
    phase: str,
    algorithm: str,
    model_variant: str,
) -> Path:
    if phase not in {TRAINING_PHASE, FINETUNING_PHASE}:
        raise ValueError(
            "Training run phase must be 'training' or 'finetuning'."
        )

    return (
        runs_root
        / dataset_name
        / phase
        / algorithm
        / model_variant
    )


def create_run_directory(
    parent: Path,
    *,
    run_name: str | None = None,
    now: datetime | None = None,
    token: str | None = None,
) -> Path:
    parent.mkdir(parents=True, exist_ok=True)
    now = now or datetime.now(timezone.utc)
    token = token or secrets.token_hex(4)
    run_id = f"run-{now.strftime('%Y%m%d-%H%M%S')}-{token}"
    if run_name is not None:
        run_id += f"__{slugify_run_name(run_name)}"

    run_dir = parent / run_id
    run_dir.mkdir()
    return run_dir


def run_manifest_path(run_dir: Path) -> Path:
    return run_dir / RUN_MANIFEST_FILENAME


def write_run_manifest(
    run_dir: Path,
    manifest: dict[str, Any],
) -> Path:
    path = run_manifest_path(run_dir)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w") as file:
        json.dump(manifest, file, indent=2, sort_keys=True)
        file.write("\n")
    temporary_path.replace(path)
    return path


def load_run_manifest(run_dir: Path) -> dict[str, Any]:
    path = run_manifest_path(run_dir)
    if not path.exists():
        raise RuntimeError(
            f"Run manifest is missing: {path}. "
            "Choose a migrated run directory or start a new run."
        )

    try:
        with path.open() as file:
            manifest = json.load(file)
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"Could not read run manifest: {path}."
        ) from exc

    if not isinstance(manifest, dict):
        raise RuntimeError(
            f"Run manifest must contain an object: {path}."
        )
    return manifest


def iter_run_directories(
    runs_root: Path,
    *,
    dataset_name: str | None = None,
    phase: str | None = None,
    algorithm: str | None = None,
) -> list[tuple[Path, dict[str, Any]]]:
    """Return manifest-backed runs under the canonical layout."""
    search_root = runs_root
    if dataset_name is not None:
        search_root = search_root / dataset_name

    if not search_root.is_dir():
        return []

    runs = []
    for manifest_path in search_root.rglob(RUN_MANIFEST_FILENAME):
        run_dir = manifest_path.parent
        try:
            manifest = load_run_manifest(run_dir)
        except RuntimeError:
            continue
        if phase is not None and manifest.get("phase") != phase:
            continue
        if algorithm is not None and manifest.get("algorithm") != algorithm:
            continue
        if (
            dataset_name is not None
            and (manifest.get("dataset") or {}).get("name")
            not in {None, dataset_name}
        ):
            continue
        runs.append((run_dir, manifest))
    return sorted(runs, key=lambda item: item[0].name)


def run_checkpoint_path(
    run_dir: Path,
    algorithm: str,
    *,
    best: bool = True,
) -> Path:
    if algorithm in {"mc", "sarsa", "q_learning", "dyna_q"}:
        suffix = ".pkl"
    else:
        suffix = ".pt"

    if best:
        best_path = run_dir / "best_checkpoint.pt"
        if best_path.is_file():
            return best_path

    return run_dir / f"checkpoint{suffix}"


def latest_complete_run(
    runs_root: Path,
    *,
    dataset_name: str,
    phase: str,
    algorithm: str,
    model_variant: str | None = None,
) -> tuple[Path, dict[str, Any], Path] | None:
    candidates = []
    for run_dir, manifest in iter_run_directories(
        runs_root,
        dataset_name=dataset_name,
        phase=phase,
        algorithm=algorithm,
    ):
        if manifest.get("status") not in {
            "completed",
            "early_stopped",
        }:
            continue
        if (
            model_variant is not None
            and manifest.get("model_variant") != model_variant
        ):
            continue
        checkpoint_path = run_checkpoint_path(
            run_dir,
            algorithm,
        )
        if not checkpoint_path.is_file():
            continue
        candidates.append(
            (
                run_dir.stat().st_mtime_ns,
                run_dir,
                manifest,
                checkpoint_path,
            )
        )

    if not candidates:
        return None

    _, run_dir, manifest, checkpoint_path = max(
        candidates,
        key=lambda item: (item[0], item[1].name),
    )
    return run_dir, manifest, checkpoint_path


def latest_complete_run_for_algorithm(
    runs_root: Path,
    *,
    algorithm: str,
    phase: str = TRAINING_PHASE,
) -> tuple[Path, dict[str, Any], Path] | None:
    candidates = []
    for run_dir, manifest in iter_run_directories(
        runs_root,
        phase=phase,
        algorithm=algorithm,
    ):
        if manifest.get("status") not in {
            "completed",
            "early_stopped",
        }:
            continue
        checkpoint_path = run_checkpoint_path(
            run_dir,
            algorithm,
        )
        if not checkpoint_path.is_file():
            continue
        candidates.append(
            (
                run_dir.stat().st_mtime_ns,
                run_dir,
                manifest,
                checkpoint_path,
            )
        )

    if not candidates:
        return None

    _, run_dir, manifest, checkpoint_path = max(
        candidates,
        key=lambda item: (item[0], item[1].name),
    )
    return run_dir, manifest, checkpoint_path
