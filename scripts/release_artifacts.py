"""Inventory and package versioned maze-rl artifacts for release."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
from typing import Any, Iterable

from scripts.run_layout import (
    TRAINING_PHASE,
    latest_complete_run,
)


VERSION_PATTERN = re.compile(r"^(v\d+)(?:_|$)")
COMPLETE_STATUSES = {"completed", "early_stopped"}
INCOMPLETE_STATUSES = {"running", "interrupted"}
DEFAULT_ALGORITHMS = ("a2c", "dqn", "grpo", "ppo", "reinforce")
RELEASE_SCHEMA_VERSION = 1
VERSION_LABELS = {
    "v1": "legacy-reference",
    "v2": "reference",
    "v3": "current-baseline",
}


@dataclass(frozen=True)
class DatasetArtifact:
    name: str
    source_path: Path
    metadata: dict[str, Any]


@dataclass(frozen=True)
class ModelArtifact:
    algorithm: str
    dataset_name: str
    checkpoint_path: Path
    summary_path: Path
    best_config_path: Path | None
    status: str
    summary: dict[str, Any]


def dataset_version(dataset_name: str) -> str | None:
    """Return the version prefix from a canonical dataset directory name."""

    match = VERSION_PATTERN.match(dataset_name)
    return None if match is None else match.group(1)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read JSON metadata: {path}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _training_summary_is_complete(summary: dict[str, Any]) -> bool:
    status = summary.get("status")
    if status in COMPLETE_STATUSES:
        return True
    if status in INCOMPLETE_STATUSES:
        return False
    if summary.get("stopped_early") is True:
        return True

    completed = summary.get(
        "task_selection_passes_completed",
        summary.get("dataset_epochs_completed"),
    )
    requested = summary.get(
        "task_selection_passes_requested",
        summary.get("dataset_epochs_requested"),
    )
    return (
        isinstance(completed, (int, float))
        and isinstance(requested, (int, float))
        and completed >= requested
    )


def _status_label(summary: dict[str, Any]) -> str:
    status = summary.get("status")
    if status in COMPLETE_STATUSES:
        return str(status)
    if summary.get("stopped_early") is True:
        return "early_stopped"
    return "completed"


def discover_datasets(
    data_root: Path,
    *,
    version: str | None = None,
    dataset_name: str | None = None,
) -> list[DatasetArtifact]:
    """Discover versioned dataset bundles and validate their metadata."""

    if dataset_name is not None:
        candidates = [data_root / dataset_name]
    else:
        candidates = sorted(data_root.iterdir()) if data_root.is_dir() else []

    datasets: list[DatasetArtifact] = []
    for path in candidates:
        if not path.is_dir() or not (path / "metadata.json").is_file():
            continue
        if dataset_name is None and dataset_version(path.name) is None:
            continue
        if version is not None and dataset_version(path.name) != version:
            continue
        datasets.append(
            DatasetArtifact(
                name=path.name,
                source_path=path,
                metadata=_read_json(path / "metadata.json"),
            )
        )

    if dataset_name is not None and not datasets:
        raise ValueError(f"Dataset bundle does not exist: {data_root / dataset_name}")
    return datasets


def discover_models(
    runs_root: Path,
    datasets: Iterable[DatasetArtifact],
) -> list[ModelArtifact]:
    """Discover complete best checkpoints associated with dataset bundles."""

    models: list[ModelArtifact] = []
    for dataset in datasets:
        for algorithm in DEFAULT_ALGORITHMS:
            selected = latest_complete_run(
                runs_root,
                dataset_name=dataset.name,
                phase=TRAINING_PHASE,
                algorithm=algorithm,
            )
            if selected is None:
                continue
            run_dir, manifest, checkpoint_path = selected
            summary_path = run_dir / "training_summary.json"
            if not summary_path.is_file():
                continue
            summary = _read_json(summary_path)
            best_config_path = (
                runs_root / dataset.name / "tuning" / f"best_config_{algorithm}.json"
            )
            models.append(
                ModelArtifact(
                    algorithm=algorithm,
                    dataset_name=dataset.name,
                    checkpoint_path=checkpoint_path,
                    summary_path=summary_path,
                    best_config_path=(
                        best_config_path if best_config_path.is_file() else None
                    ),
                    status=_status_label(summary),
                    summary=summary,
                )
            )
    return models


def build_release_inventory(
    *,
    data_root: Path,
    runs_root: Path,
    version: str,
    dataset_name: str | None = None,
) -> dict[str, Any]:
    """Build a JSON-serializable inventory for one release version."""

    datasets = discover_datasets(
        data_root,
        version=version,
        dataset_name=dataset_name,
    )
    if not datasets:
        raise ValueError(f"No versioned dataset bundle found for {version}.")
    if len(datasets) > 1 and dataset_name is None:
        names = ", ".join(dataset.name for dataset in datasets)
        raise ValueError(
            f"Version {version} has multiple dataset bundles ({names}); "
            "pass --dataset-name to select one."
        )

    all_version_datasets = discover_datasets(data_root, version=version)
    release_id = f"artifact-{version}"
    if len(all_version_datasets) > 1:
        release_id = f"artifact-{datasets[0].name}"

    models = discover_models(runs_root, datasets)
    return {
        "version": version,
        "release_id": release_id,
        "label": VERSION_LABELS.get(version, "reference"),
        "datasets": [
            {
                "name": dataset.name,
                "source_path": str(dataset.source_path),
                "metadata": dataset.metadata,
                "tuning_results_path": (
                    str(runs_root / dataset.name / "tuning" / "tuning_results.csv")
                    if (runs_root / dataset.name / "tuning" / "tuning_results.csv").is_file()
                    else None
                ),
            }
            for dataset in datasets
        ],
        "models": [
            {
                "algorithm": model.algorithm,
                "dataset_name": model.dataset_name,
                "checkpoint_path": str(model.checkpoint_path),
                "summary_path": str(model.summary_path),
                "best_config_path": (
                    None
                    if model.best_config_path is None
                    else str(model.best_config_path)
                ),
                "status": model.status,
                "best_validation": model.summary.get("best_validation"),
            }
            for model in models
        ],
    }


def discover_versions(data_root: Path) -> list[str]:
    """Return version prefixes represented by dataset bundles."""

    versions = {
        dataset_version(path.name)
        for path in data_root.iterdir()
        if path.is_dir() and (path / "metadata.json").is_file()
    } if data_root.is_dir() else set()
    return sorted((version for version in versions if version is not None), key=_version_key)


def _version_key(version: str) -> int:
    return int(version[1:])


def _git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _copy_tree(source: Path, destination: Path) -> list[Path]:
    copied: list[Path] = []
    for source_file in sorted(path for path in source.rglob("*") if path.is_file()):
        relative = source_file.relative_to(source)
        destination_file = destination / relative
        destination_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_file, destination_file)
        copied.append(destination_file)
    return copied


def _write_release_readme(
    path: Path,
    inventory: dict[str, Any],
    source_commit: str | None,
) -> None:
    lines = [
        f"# maze-rl artifact release {inventory['version']}",
        "",
        f"Release ID: `{inventory['release_id']}`  ",
        f"Status: `{inventory['label']}`  ",
        f"Source commit: `{source_commit or 'unknown'}`",
        "",
        "This bundle contains immutable dataset and best-checkpoint artifacts.",
        "Tuning trials, resumable training state, and intermediate checkpoints "
        "are intentionally excluded.",
        "",
        "## Contents",
        "",
    ]
    for dataset in inventory["datasets"]:
        lines.append(f"- Dataset: `{dataset['name']}`")
    for model in inventory["models"]:
        lines.append(
            f"- `{model['algorithm']}` model from `{model['dataset_name']}` "
            f"({model['status']})"
        )
    if not inventory["models"]:
        lines.append("- No complete model checkpoints were available.")

    lines.extend(
        [
            "",
            "## Fine-tuning",
            "",
            "Run the project training command from a maze-rl checkout and "
            "point it at the extracted bundle:",
            "",
            "```bash",
            "python scripts/train.py \\",
            "  --algo <algorithm> \\",
            "  --dataset /path/to/maze-rl-artifacts-<version>/datasets/<dataset> \\",
            "  --init-checkpoint /path/to/maze-rl-artifacts-<version>/models/"
            "<dataset>/<algorithm>/best_checkpoint.pt",
            "```",
            "",
            "The checkpoint and target dataset must use compatible maze "
            "dimensions, action counts, and encoder settings.",
            "",
            "File integrity is recorded in `manifest.json`.",
            "",
        ]
    )
    path.write_text("\n".join(lines))


def _relative_repo_path(path: Path) -> str:
    return path.as_posix()


def export_release(
    *,
    data_root: Path,
    runs_root: Path,
    version: str,
    output_dir: Path,
    dataset_name: str | None = None,
    source_commit: str | None = None,
    force: bool = False,
) -> tuple[Path, Path]:
    """Export a release directory and tarball, returning both paths."""

    inventory = build_release_inventory(
        data_root=data_root,
        runs_root=runs_root,
        version=version,
        dataset_name=dataset_name,
    )
    source_commit = source_commit or _git_commit()
    stage_dir = output_dir / f"maze-rl-artifacts-{version}"
    archive_path = output_dir / f"maze-rl-artifacts-{version}.tar.gz"
    if stage_dir.exists() or archive_path.exists():
        if not force:
            raise FileExistsError(
                f"Release output already exists; pass --force to replace it: "
                f"{stage_dir}"
            )
        if stage_dir.exists():
            shutil.rmtree(stage_dir)
        if archive_path.exists():
            archive_path.unlink()

    stage_dir.mkdir(parents=True, exist_ok=False)
    release_files: list[dict[str, Any]] = []

    def record(path: Path, role: str) -> None:
        release_files.append(
            {
                "path": path.relative_to(stage_dir).as_posix(),
                "role": role,
                "bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }
        )

    for dataset in inventory["datasets"]:
        source = Path(dataset["source_path"])
        destination = stage_dir / "datasets" / dataset["name"]
        copied = _copy_tree(source, destination)
        for path in copied:
            record(path, "dataset")

        tuning_results_path = dataset.get("tuning_results_path")
        if tuning_results_path is not None:
            tuning_results = (
                stage_dir / "tuning" / dataset["name"] / "tuning_results.csv"
            )
            tuning_results.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(tuning_results_path, tuning_results)
            record(tuning_results, "tuning_results")

    exported_models: list[dict[str, Any]] = []
    for model in inventory["models"]:
        model_root = (
            stage_dir
            / "models"
            / model["dataset_name"]
            / model["algorithm"]
        )
        model_root.mkdir(parents=True, exist_ok=True)
        checkpoint = model_root / "best_checkpoint.pt"
        shutil.copy2(model["checkpoint_path"], checkpoint)
        record(checkpoint, "model_checkpoint")

        summary = model_root / "training_summary.json"
        shutil.copy2(model["summary_path"], summary)
        record(summary, "training_summary")

        best_config = model.get("best_config_path")
        if best_config is not None:
            config = model_root / "best_config.json"
            shutil.copy2(best_config, config)
            record(config, "best_config")

        exported_model = dict(model)
        exported_model["checkpoint"] = checkpoint.relative_to(stage_dir).as_posix()
        exported_model["training_summary"] = summary.relative_to(stage_dir).as_posix()
        exported_model["best_config"] = (
            None
            if best_config is None
            else config.relative_to(stage_dir).as_posix()
        )
        for key in ("checkpoint_path", "summary_path", "best_config_path"):
            exported_model.pop(key, None)
        exported_models.append(exported_model)

    readme_path = stage_dir / "README.md"
    _write_release_readme(readme_path, inventory, source_commit)
    record(readme_path, "release_readme")

    manifest = {
        "schema_version": RELEASE_SCHEMA_VERSION,
        "release_id": inventory["release_id"],
        "version": inventory["version"],
        "label": inventory["label"],
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_commit": source_commit,
        "datasets": [
            {
                "name": dataset["name"],
                "metadata": dataset["metadata"],
                "directory": f"datasets/{dataset['name']}",
                "tuning_results": (
                    None
                    if dataset.get("tuning_results_path") is None
                    else f"tuning/{dataset['name']}/tuning_results.csv"
                ),
            }
            for dataset in inventory["datasets"]
        ],
        "models": exported_models,
        "files": sorted(release_files, key=lambda item: item["path"]),
    }
    manifest_path = stage_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")

    output_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "w:gz") as archive:
        archive.add(stage_dir, arcname=stage_dir.name)
    return stage_dir, archive_path


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Inventory and package versioned maze-rl artifacts."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_roots(command_parser: argparse.ArgumentParser) -> None:
        command_parser.add_argument(
            "--data-root",
            type=Path,
            default=Path("data/datasets"),
        )
        command_parser.add_argument(
            "--runs-root",
            type=Path,
            default=Path("runs/dnn"),
        )

    inventory = subparsers.add_parser(
        "inventory",
        help="List release-ready datasets and complete best checkpoints.",
    )
    add_roots(inventory)
    inventory.add_argument("--version")
    inventory.add_argument("--dataset-name")
    inventory.add_argument(
        "--format",
        choices=("text", "json"),
        default="text",
    )

    export = subparsers.add_parser(
        "export",
        help="Create a GitHub-ready release directory and tarball.",
    )
    add_roots(export)
    export.add_argument("--version", required=True)
    export.add_argument("--dataset-name")
    export.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/releases"),
    )
    export.add_argument("--source-commit")
    export.add_argument("--force", action="store_true")
    return parser


def main() -> int:
    args = _build_parser().parse_args()
    if args.command == "inventory":
        if args.version:
            selections = [(args.version, args.dataset_name)]
        else:
            selections = []
            for version in discover_versions(args.data_root):
                datasets = discover_datasets(args.data_root, version=version)
                selections.extend((version, dataset.name) for dataset in datasets)
        inventories = [
            build_release_inventory(
                data_root=args.data_root,
                runs_root=args.runs_root,
                version=version,
                dataset_name=dataset_name,
            )
            for version, dataset_name in selections
        ]
        if args.format == "json":
            print(json.dumps(inventories, indent=2, sort_keys=True))
        else:
            for inventory in inventories:
                print(
                    f"{inventory['release_id']}: "
                    f"{len(inventory['datasets'])} dataset(s), "
                    f"{len(inventory['models'])} complete model(s), "
                    f"{inventory['label']}"
                )
        return 0

    stage_dir, archive_path = export_release(
        data_root=args.data_root,
        runs_root=args.runs_root,
        version=args.version,
        output_dir=args.output_dir,
        dataset_name=args.dataset_name,
        source_commit=args.source_commit,
        force=args.force,
    )
    print(f"Release directory: {stage_dir}")
    print(f"Release archive: {archive_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
