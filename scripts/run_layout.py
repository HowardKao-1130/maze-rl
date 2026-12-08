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
