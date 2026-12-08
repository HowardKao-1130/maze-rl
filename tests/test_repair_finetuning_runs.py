from __future__ import annotations

import json
from pathlib import Path

import torch

from scripts.repair_finetuning_runs import repair_run
from scripts.run_layout import write_run_manifest


def make_run(
    root: Path,
    dataset: str,
    phase: str,
    algorithm: str,
    variant: str,
    run_id: str,
    *,
    status: str,
    parent_checkpoint: str | None = None,
) -> Path:
    run_dir = root / "dnn" / dataset / phase / algorithm / variant / run_id
    run_dir.mkdir(parents=True)
    write_run_manifest(
        run_dir,
        {
            "schema_version": 1,
            "run_id": run_id,
            "phase": phase,
            "dataset": {"name": dataset, "path": None},
            "algorithm": algorithm,
            "model_variant": variant,
            "status": status,
            "initialization": (
                {
                    "mode": "checkpoint",
                    "parent_checkpoint": parent_checkpoint,
                }
                if parent_checkpoint
                else {"mode": "fresh", "parent_checkpoint": None}
            ),
        },
    )
    return run_dir


def test_repair_moves_finetuning_and_reconciles_orphans(tmp_path):
    runs_root = tmp_path / "runs"
    parent = make_run(
        runs_root,
        "v3_dataset",
        "training",
        "grpo",
        "cnn-residual-l4",
        "run-parent",
        status="completed",
    )
    (parent / "best_checkpoint.pt").write_bytes(b"parent")

    old_parent_path = (
        "runs/dnn/v3_dataset/training/grpo/best_checkpoint.pt"
    )
    source = make_run(
        runs_root,
        "v4_dataset",
        "training",
        "grpo",
        "cnn-residual-l4",
        "run-child",
        status="completed",
        parent_checkpoint=old_parent_path,
    )
    (source / "metrics.csv").write_text("old")
    (source / "training_summary.json").write_text(
        json.dumps(
            {
                "status": "running",
                "initial_checkpoint": old_parent_path,
                "checkpoint_path": str(source / "checkpoint.pt"),
                "training_state_path": str(source / "training_state.pt"),
            }
        )
    )
    torch.save(
        {"metadata": {"initial_checkpoint": old_parent_path}},
        source / "training_state.pt",
    )

    algorithm_dir = source.parents[1]
    (algorithm_dir / "metrics.csv").write_text("new")
    torch.save(
        {"metadata": {"initial_checkpoint": old_parent_path}},
        algorithm_dir / "training_state.pt",
    )

    target, _ = repair_run(source, runs_root=runs_root)

    assert target == (
        runs_root
        / "dnn"
        / "v4_dataset"
        / "finetuning"
        / "grpo"
        / "cnn-residual-l4"
        / "run-child"
    )
    assert not source.exists()
    assert not (algorithm_dir / "metrics.csv").exists()
    assert (target / "metrics.csv").read_text() == "new"
    assert (target / "metrics.csv.pre-repair").read_text() == "old"

    manifest = json.loads((target / "run.json").read_text())
    assert manifest["phase"] == "finetuning"
    assert manifest["status"] == "running"
    assert manifest["initialization"]["parent_checkpoint"] == str(
        parent / "best_checkpoint.pt"
    )

    state = torch.load(
        target / "training_state.pt",
        map_location="cpu",
        weights_only=False,
    )
    assert state["metadata"]["initial_checkpoint"] == str(
        parent / "best_checkpoint.pt"
    )
    assert state["metadata"]["phase"] == "finetuning"
    assert state["metadata"]["run_id"] == "run-child"
