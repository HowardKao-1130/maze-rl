from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.migrate_runs import (
    apply_migration,
    plan_migration,
)


def write_legacy_dnn_run(root: Path) -> Path:
    run_dir = root / "dnn" / "v3_dataset" / "training" / "ppo"
    run_dir.mkdir(parents=True)
    (run_dir / "best_checkpoint.pt").write_bytes(b"checkpoint")
    (run_dir / "metrics.csv").write_text("episode\n1\n")
    (run_dir / "training_summary.json").write_text(
        json.dumps(
            {
                "algorithm": "ppo",
                "network_architecture": "residual",
                "residual_layers": 4,
                "status": "early_stopped",
            }
        )
    )
    return run_dir


def test_plan_migration_uses_training_metadata_for_variant(tmp_path):
    source = write_legacy_dnn_run(tmp_path / "runs")

    plans = plan_migration(tmp_path / "runs")

    assert len(plans) == 1
    assert plans[0].source_dir == source
    assert (
        plans[0].destination_dir.parent
        == tmp_path
        / "runs"
        / "dnn"
        / "v3_dataset"
        / "training"
        / "ppo"
        / "cnn-residual-l4"
    )
    assert plans[0].manifest["status"] == "early_stopped"
    assert plans[0].manifest["dataset"]["name"] == "v3_dataset"


def test_apply_migration_moves_artifacts_and_writes_manifest(tmp_path):
    runs_root = tmp_path / "runs"
    source = write_legacy_dnn_run(runs_root)
    plan = plan_migration(runs_root)[0]

    apply_migration([plan])

    assert not (source / "best_checkpoint.pt").exists()
    assert not (source / "training_summary.json").exists()
    assert (plan.destination_dir / "best_checkpoint.pt").read_bytes() == (
        b"checkpoint"
    )
    manifest = json.loads(
        (plan.destination_dir / "run.json").read_text()
    )
    assert manifest["model_variant"] == "cnn-residual-l4"
    assert manifest["migration"]["source_path"] == str(source)


def test_plan_migration_classifies_checkpoint_initialization_as_finetuning(
    tmp_path,
):
    runs_root = tmp_path / "runs"
    source = write_legacy_dnn_run(runs_root)
    summary = json.loads(
        (source / "training_summary.json").read_text()
    )
    summary["initial_checkpoint"] = "runs/dnn/v2/training/ppo/best_checkpoint.pt"
    (source / "training_summary.json").write_text(json.dumps(summary))

    plan = plan_migration(runs_root)[0]

    assert plan.manifest["phase"] == "finetuning"
    assert plan.manifest["initialization"] == {
        "mode": "checkpoint",
        "parent_checkpoint": summary["initial_checkpoint"],
    }


def test_tabular_migration_requires_dataset_identity(tmp_path):
    source = tmp_path / "runs" / "tabular" / "training" / "q_learning"
    source.mkdir(parents=True)
    (source / "checkpoint.pkl").write_bytes(b"checkpoint")

    with pytest.raises(ValueError, match="tabular-dataset-name"):
        plan_migration(tmp_path / "runs")


def test_tabular_migration_uses_explicit_dataset_identity(tmp_path):
    runs_root = tmp_path / "runs"
    source = runs_root / "tabular" / "training" / "q_learning"
    source.mkdir(parents=True)
    (source / "checkpoint.pkl").write_bytes(b"checkpoint")

    plan = plan_migration(
        runs_root,
        tabular_dataset_name="v1_tabular_reference",
    )[0]

    assert plan.destination_dir.parent == (
        runs_root
        / "tabular"
        / "v1_tabular_reference"
        / "training"
        / "q_learning"
        / "tabular"
    )
    assert plan.manifest["status"] == "completed"
