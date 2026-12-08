# Artifact releases

The repository keeps versioned datasets and trained agents as reproducible
release families. Dataset versions are intentionally immutable: `v1`, `v2`,
and `v3` remain available for historical comparison even when a newer version
is the current baseline.

## Release contents

The release exporter includes:

- complete dataset bundles and their metadata;
- complete agents' `best_checkpoint.pt` files;
- training summaries and available tuned configuration files;
- aggregate `tuning_results.csv` when a tuning study is available;
- a generated README and checksummed `manifest.json`.

It excludes tuning trial directories, intermediate checkpoints, plots, metrics
histories, and resumable `training_state.pt` files by default. Those files
remain useful for local investigation but are not required for inference or
fine-tuning.

The current labels are:

- `v1`: `legacy-reference`;
- `v2`: `reference`;
- `v3`: `current-baseline`.

## Inventory

Inspect all locally available versioned bundles and complete models:

```bash
python scripts/release_artifacts.py inventory
```

Use JSON output for automation:

```bash
python scripts/release_artifacts.py inventory --format json
```

## Export a GitHub Release asset

Create a local release directory and compressed archive. Generated files are
ignored under `artifacts/` so large model files do not enter Git history:

```bash
python scripts/release_artifacts.py export \
  --version v3 \
  --output-dir artifacts/releases
```

Repeat for `v1` and `v2`. The output archive can be attached to a GitHub
Release using the matching tag `artifact-v1`, `artifact-v2`, or `artifact-v3`.
Do not overwrite an existing export without explicitly passing `--force`.

Versions with multiple dataset bundles, such as future `v4` variants, require
an explicit dataset selection:

```bash
python scripts/release_artifacts.py export \
  --version v4 \
  --dataset-name v4_handcrafted_mixed_es \
  --output-dir artifacts/releases
```

For multi-bundle versions, use the generated release ID as the GitHub tag;
for example, `artifact-v4_handcrafted_mixed_es`.

## Fine-tuning from a release

Extract the archive, keep a checkout of this repository for the training
scripts, and pass the extracted dataset and checkpoint paths:

```bash
python scripts/train.py \
  --algo ppo \
  --dataset /path/to/maze-rl-artifacts-v3/datasets/<dataset> \
  --init-checkpoint /path/to/maze-rl-artifacts-v3/models/<dataset>/ppo/best_checkpoint.pt
```

The fine-tuning invocation creates a new run under the target dataset's
`finetuning` phase. It never overwrites the source training run.

The checkpoint and target dataset must have compatible maze dimensions, action
counts, and encoder settings. The release manifest records the source commit,
model metadata, and SHA-256 checksums needed to audit the bundle.
