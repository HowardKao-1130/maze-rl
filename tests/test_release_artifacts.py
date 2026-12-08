from __future__ import annotations

import json
import tarfile

from scripts.release_artifacts import (
    build_release_inventory,
    export_release,
)


def write_dataset(root, name: str) -> None:
    dataset = root / name
    dataset.mkdir(parents=True)
    (dataset / "metadata.json").write_text(
        json.dumps({"dataset_id": name, "height": 11, "width": 11})
    )
    (dataset / "train.npz").write_bytes(b"train")
    (dataset / "validation.npz").write_bytes(b"validation")


def write_model(root, dataset_name: str, algorithm: str, *, complete: bool) -> None:
    model = (
        root
        / dataset_name
        / "training"
        / algorithm
        / "cnn-baseline"
        / "run-20261208-000001"
    )
    model.mkdir(parents=True)
    (model / "best_checkpoint.pt").write_bytes(
        f"{algorithm}-checkpoint".encode()
    )
    (model / "training_summary.json").write_text(
        json.dumps(
            {
                "status": "completed" if complete else "running",
                "algorithm": algorithm,
                "best_validation": {"success_rate": 0.9},
            }
        )
    )
    (model / "run.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "run_id": "run-20261208-000001",
                "phase": "training",
                "algorithm": algorithm,
                "model_variant": "cnn-baseline",
                "status": "completed" if complete else "running",
            }
        )
    )


def test_inventory_excludes_incomplete_models(tmp_path):
    data_root = tmp_path / "data" / "datasets"
    runs_root = tmp_path / "runs" / "dnn"
    write_dataset(data_root, "v1_dataset_demo")
    write_model(runs_root, "v1_dataset_demo", "ppo", complete=True)
    write_model(runs_root, "v1_dataset_demo", "dqn", complete=False)

    inventory = build_release_inventory(
        data_root=data_root,
        runs_root=runs_root,
        version="v1",
    )

    assert [model["algorithm"] for model in inventory["models"]] == ["ppo"]
    assert inventory["label"] == "legacy-reference"


def test_export_contains_manifest_hashes_and_release_files(tmp_path):
    data_root = tmp_path / "data" / "datasets"
    runs_root = tmp_path / "runs" / "dnn"
    output_root = tmp_path / "artifacts"
    write_dataset(data_root, "v3_dataset_demo")
    write_model(runs_root, "v3_dataset_demo", "ppo", complete=True)
    tuning_root = runs_root / "v3_dataset_demo" / "tuning"
    tuning_root.mkdir(parents=True)
    (tuning_root / "tuning_results.csv").write_text("trial,objective\n1,0.9\n")

    stage_dir, archive_path = export_release(
        data_root=data_root,
        runs_root=runs_root,
        version="v3",
        output_dir=output_root,
        source_commit="test-commit",
    )

    manifest = json.loads((stage_dir / "manifest.json").read_text())
    paths = {entry["path"] for entry in manifest["files"]}
    assert manifest["source_commit"] == "test-commit"
    assert "datasets/v3_dataset_demo/train.npz" in paths
    assert "models/v3_dataset_demo/ppo/best_checkpoint.pt" in paths
    assert "tuning/v3_dataset_demo/tuning_results.csv" in paths
    assert all(len(entry["sha256"]) == 64 for entry in manifest["files"])

    with tarfile.open(archive_path, "r:gz") as archive:
        names = set(archive.getnames())
    assert f"{stage_dir.name}/manifest.json" in names
    assert (
        f"{stage_dir.name}/models/v3_dataset_demo/ppo/best_checkpoint.pt"
        in names
    )
