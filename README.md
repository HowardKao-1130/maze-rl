# maze-rl
practice project for RL

## Interactive Maze Inference

Launch a local editor for a hand-configured maze and compare the latest
completed agents in parallel. The editor displays two rows and three columns:
`(0, 0)` is the editable source maze, followed by `a2c`, `dqn`, `grpo`, `ppo`,
and `reinforce` in alphabetical order. The grid defaults to the 11x11
dimensions used by the current trained checkpoints, but both dimensions are
configurable:

```bash
python scripts/interactive_maze.py
```

The editor uses the active Matplotlib GUI backend. If Matplotlib is configured
for headless plotting, launch it explicitly with QtAgg:

```bash
MPLBACKEND=QtAgg python scripts/interactive_maze.py
```

On startup, each algorithm uses its latest completed dataset version. Dataset
directories beginning with `v<version>` are supported, including versions
beyond `v3`. To inspect every completed version of one algorithm, pass its
name:

```bash
python scripts/interactive_maze.py --algo ppo
```

Use the Rotate, Flip, and Invert controls to transform the complete task,
including walls, start, and goal. Invert swaps the start and goal positions.
Add `--value` to annotate the current action cells
with the same yellow highlight and ranks from 1 (highest estimate) to 4
(lowest). The best-action arrow is red. The heatmap is generated from the
latest current-state inference and updates as the agent moves. In value mode,
use the Animation speed slider to adjust playback from 400 to 1200 ms per
frame.

When multiple checkpoints exist for the same version, their dataset suffixes
are included in the panel labels, such as `v4_handcrafted_augmented` and
`v4_handcrafted_mixed_es`. Completed fine-tuning runs are shown separately with
a `_finetuned` suffix and retain their parent checkpoint metadata. If an
algorithm has no completed checkpoint, its panel remains reserved and says
`Training not complete`. Build the source layout
by choosing Wall, Start, or Goal mode. In Wall mode, click a cell to toggle it;
drag from an empty cell to paint walls or from a wall cell to erase them. The
temporary Fill walls button fills every editable cell at once.
Start and Goal cells are never overwritten. The source title shows the current
optimal path length. Press Run inference to copy the layout into
the agent panels and run each agent independently. Each panel displays its own
rollout and happy/sad result face. For a checkpoint trained on another grid
size, pass `--height N --width M`; all available checkpoints must match those
dimensions. Each inference run is appended to
`runs/interactive_maze/failure_runs.jsonl`, including the maze snapshot and
failed/missed agents. Each failure is deduplicated by exact maze layout,
unordered start/goal pair, algorithm, and version, so a task and its reversed
start/goal pair share one record. Action/position trajectories are intentionally
not stored because the current goal is a compact failure/task catalogue.
Override the destination with `--failure-log PATH` when needed.

The Edit mode box also has `Load random train` and `Load random val` buttons.
They load an unseeded task from the v3 dataset: train samples from `train.npz`
or `train_tune.npz`, while val samples from `validation.npz`,
`validation_tune.npz`, or `validation_natural.npz`. Enter a one-based row
number in `Log row` and press `Load row` to restore the task configuration
stored in that row of `runs/interactive_maze/failure_runs.jsonl`. The log path
can be changed with `--failure-log`.

## Command Reference

The commands below use automatic dataset naming and store generated
datasets under `data/datasets`. Replace `<dataset-name>` with the directory
name printed by dataset generation, or pass an explicit dataset directory.

### Generate a regular dataset

```bash
python scripts/generate_dataset.py \
  --train-mazes 5000 \
  --validation-mazes 500 \
  --test-mazes 500 \
  --tasks-per-maze 5
```

### Detect duplicate layouts

Scan a dataset bundle, or pass one or more split files, to report exact
duplicates, D4-equivalent layouts (rotations/reflections), and layouts within
ten differing wall-grid cells. The interactive failure log can be scanned
directly as well. Inputs are read-only; no layouts are removed or rewritten.

```bash
python scripts/detect_duplicate_layouts.py \
  --dataset data/datasets/<dataset-name>
```

For the Interactive Maze failure log:

```bash
python scripts/detect_duplicate_layouts.py \
  --failure-log runs/interactive_maze/failure_runs.jsonl
```

Near matches use sampled-cell screening followed by an exact D4-aware Hamming
distance check, so the default mode cannot produce false positives but may
miss a near pair in unusual cases. The terminal output shows up to 1,000
matches. Use `--exhaustive` when the input is small and every pair must be
compared. For failure logs, the detector also aligns the recorded initial
start position under each D4 transform, treats a one-cell Manhattan change as
a start displacement by default, and recognizes reversed start/goal tasks.
The log does not contain later agent trajectory positions.

### Generate a stratified dataset

Add `--stratify` to select tasks using shared difficulty buckets and path
deduplication. The following command uses the default 0:60:40 short/medium/long
task allocation and a `0.7` deduplication threshold; pass the budget and
threshold flags explicitly when you want those settings recorded in the
command:

```bash
python scripts/generate_dataset.py \
  --train-mazes 5000 \
  --validation-mazes 500 \
  --test-mazes 500 \
  --tasks-per-maze 5 \
  --stratify \
  --short-budget 0.0 \
  --medium-budget 0.6 \
  --long-budget 0.4 \
  --dedupe-threshold 0.7
```

If the output already contains dataset artifacts, the generator prompts to
`resume` or `override`; use `--resume` to select resume behavior directly.
Resume generates only missing splits and preserves completed ones.

### Augment handcrafted failure tasks

Build a new, split-aware dataset from the tracked interactive failure log:

```bash
PYTHONPATH=src:. python scripts/augment_failure_log.py \
  --failure-log runs/interactive_maze/failure_runs.jsonl \
  --output-dir data/datasets/handcrafted_augmented \
  --layout-change-variants-per-task 2 \
  --max-variants-per-family 64 \
  --max-layout-cell-changes 4 \
  --max-path-increase 5
```

The pipeline groups D4-equivalent wall layouts into atomic source families,
stratifies those families by optimal path length, and assigns each family to
exactly one of `train.npz`, `validation.npz`, or `test.npz`. It then generates
spatial/reversal variants and bounded layout cell changes without shortening
the source task's optimal path. Each split also contains `family_indices`,
`source_record_indices`, `optimal_path_lengths`, and inverse family
`variant_weights` for downstream sampling and auditability. The current command
emits the weights; training-sampler integration is a separate step.

For early stopping when the handcrafted source is especially scarce, use the
explicit mixed-family development mode:

```bash
PYTHONPATH=src:. python scripts/augment_failure_log.py \
  --failure-log runs/interactive_maze/failure_runs.jsonl \
  --output-dir data/datasets/handcrafted_mixed_es \
  --split-mode mixed-family-es \
  --layout-change-variants-per-task 2 \
  --max-variants-per-family 64 \
  --max-layout-cell-changes 4 \
  --max-path-increase 5
```

`mixed-family-es` keeps the test families fully held out, then splits the
remaining development families into `train.npz` and a same-family
`validation.npz` at augmentation-group boundaries. A group contains all
spatial and endpoint-reversal variants of one source task and layout change.
This validation split is intended only for checkpoint selection and early
stopping; it is not an unseen-layout generalization result. At least one
layout-change variant per source task (or multiple source tasks in a family) is needed
to form a meaningful held-out group. The selected mode is recorded in
`metadata.json`.

### Train an agent

Train a neural agent against a dataset bundle. The bundle name automatically
resolves the full training and validation splits from the same directory:

```bash
python scripts/train.py \
  --algo ppo \
  --dataset <dataset-name> \
  --rollouts-per-task 1000 \
  --plot
```

Neural training automatically uses the best configuration produced by tuning
when `--dataset` names a dataset bundle. During fine-tuning with
`--init-checkpoint`, the best config associated with the initial checkpoint
takes precedence over the target dataset's config:

```bash
python scripts/train.py \
  --algo ppo \
  --dataset <dataset-name> \
  --rollouts-per-task 1000
```

The equivalent explicit form is still supported with `--best-config`. Explicit
neural hyperparameters override values loaded from the best config. Training
against a raw `.npz` file must provide an explicit `--best-config` path if tuned
values are desired; otherwise the agent constructor defaults are used.

`train.py` contains the shared implementation for both tabular and neural
agents. Supported algorithms include `mc`, `sarsa`, `q_learning`, `dyna_q`, `dqn`,
`reinforce`, `a2c`, `ppo`, and `grpo`. Fresh invocations create a new run;
`--resume` and `--overwrite` require an exact `--run-dir`.

### Tune a neural agent

Run a 20-combination sweep with Optuna's TPE sampler, which is the default:

```bash
python scripts/tune_dnn.py \
  --algo ppo \
  --dataset <dataset-name> \
  --hyperparameter-combinations 20 \
  --rollouts-per-task 200
```

Use a seeded random sampler when preferred:

```bash
python scripts/tune_dnn.py \
  --algo ppo \
  --dataset <dataset-name> \
  --sampler random \
  --hyperparameter-combinations 20 \
  --rollouts-per-task 200
```

Tuning automatically uses `train_tune.npz` and `validation_tune.npz` when they
are present. New sweeps receive new trial directories. Use `--resume` to
continue a known tuning run directly; use a new output directory for an
independent sweep.

### Summarize training runs

Create training-history plots for all runs under a dataset's training output:

```bash
python scripts/summarize_training_runs.py \
  --dataset <dataset-name> \
  --metric mean_path_efficiency
```

Use `--runs-dir` and `--output-dir` to scan a custom canonical run tree or
write the plots elsewhere.

### Summarize tuning runs

Create validation heatmaps, trial grids, training-progress plots, and
hyperparameter parallel-coordinate plots:

```bash
python scripts/summarize_tuning_runs.py \
  --dataset <dataset-name> \
  --metric mean_path_efficiency
```

Use `--runs-dir` and `--output-dir` for custom canonical tuning and summary
locations.

## Dataset Splits

Generate datasets with multiple tasks per layout:

```bash
python scripts/generate_dataset.py --train-mazes 1000 --validation-mazes 200 --test-mazes 200 --tasks-per-maze 5
```

If known dataset files already exist in the output directory, the generator
prompts to override them or resume. Resume loads the existing components and
generates only missing splits; `--resume` selects that behavior directly.

The split sizes control the number of unique layouts. `--train`,
`--validation`, and `--test` remain accepted aliases for those maze counts.
Each layout gets `--tasks-per-maze` valid start/goal tasks.
The minimum eligible shortest-path length defaults to `3` and is configurable
with `--min-path-length`.

Pass `--stratify` to select training, validation, and test tasks using common distance buckets and
expected pairwise directed path-Jaccard deduplication. The deduplication
threshold defaults to `0.7` and is configurable with `--dedupe-threshold`.
For each task pair, the metric averages directed edge-Jaccard similarity over
independently selected shortest-path pairs. Small path sets are evaluated
exactly; larger path sets use a reproducible uniform-path estimate. Similarity
deduplication is applied independently within each layout and difficulty bucket;
tasks in different buckets are not compared. Bucket budgets are
configurable with `--short-budget`, `--medium-budget`, and `--long-budget`,
which default to `0.00`, `0.60`, and `0.40`; the short bucket is therefore
unused by default and the medium:long ratio is 3:2. Stratified dataset names record
these settings, for example
`stratified_s00_m60_l40_dedupe070`.

In stratified mode, each candidate layout is indexed once and must have enough
candidate geometry for every requested bucket. The complete fixed per-layout
task assignment is selected before the layout is accepted; selected task pairs
are retained, so the generator does not perform a second indexing or task
selection pass.

The filtered/stratified validation and test splits use shared absolute
difficulty boundaries. By default, short tasks are unused, the minimum path
length is `3`, Medium tasks have length `3-15`, and Long tasks have length
`> 15`. Override the first two cutoffs with `--short-max-path-length` and
`--medium-max-path-length`. Stratified generation assigns the same bucket
quota to every layout; with the defaults, every layout starts with three
Medium and two Long tasks. Layouts must have enough raw candidates and must
successfully produce that fixed assignment under the configured deduplication
search. Tasks are never transferred between layouts. Generation and selection
attempt counts are recorded in `metadata.json`.

Generation saves each completed split immediately. If generation is
interrupted, rerun with `--resume` to load existing split files and generate
only the missing splits. Without `--resume`, an existing dataset prompts for
confirmation and removes the known dataset files before starting over.

Print split, bucket, contribution, and optimal-path summaries with:

```bash
python scripts/summarize_dataset.py \
  --dataset data/datasets/<dataset-name> \
  --output-json data/datasets/<dataset-name>/dataset_summary.json
```

When training against a stratified dataset bundle, periodic validation reports
`train`, `train-greedy`, `val`, `val-same`, and `val-natural`. `val` is the
primary filtered/stratified split used for ordinary training's best-checkpoint
selection and early stopping. The generator also writes `train_tune.npz` and
`validation_tune.npz`; ordinary training does not load or plot either tuning
split.

- `data/datasets/<dataset>/train.npz`: seen tasks for training and memorization
  evaluation.
- `data/datasets/<dataset>/train_tune.npz`: `train-tune`, a reproducible subset of training
  layouts used to reduce the cost of hyperparameter trials. It contains up to
  100 layouts, capped by the full training size.
- `data/datasets/<dataset>/validation.npz`: `val`, filtered layouts with
  stratified tasks.
- `data/datasets/<dataset>/validation_tune.npz`: `val-tune`, a validation subset generated like
  `val` with up to 40 layouts, capped by the full validation size, used
  automatically only by tuning.
- `data/datasets/<dataset>/same_layout_new_goals.npz`: `val-same`, validation-sized randomly
  selected tasks on training layouts.
- `data/datasets/<dataset>/validation_natural.npz`: `val-natural`, independently generated
  natural layouts and randomly selected tasks.
- `data/datasets/<dataset>/test.npz`: `test`, filtered layouts with stratified tasks.
- `data/datasets/<dataset>/test_natural.npz`: `test-natural`, independently generated natural
  layouts and randomly selected tasks.

Some migrated generalization bundles record a
`tuning_source_dataset` in `metadata.json`. For those bundles,
`train_tune.npz` and `validation_tune.npz` are exact copies of the historical
tuning source's `train.npz` and `validation.npz`; the ordinary `train.npz` and
`validation.npz` files remain the target dataset used for final training.
Their `same_layout_new_goals.npz` remains target-local because `val-same` is a
monitoring-only split and does not select hyperparameters or checkpoints.

## Training Metrics

Training uses `--rollouts-per-task` as the top-level exposure budget: each
selected training task is allowed roughly that many rollout attempts. For
single-rollout agents, one task selection produces one rollout. For grouped
agents such as GRPO, one task selection produces `--rollout-group-size`
rollouts, so the number of internal task-selection passes is
`ceil(rollouts_per_task / rollout_group_size)`.

GRPO collects active rollout groups with batched policy inference while
keeping each environment trajectory independent. This reduces per-step model
overhead without changing the group-relative update or checkpoint format. If a
run is interrupted during a round, resume continues from the most recent
completed round; the incomplete in-flight round is collected again.

With 1000 layouts and 5 tasks per layout, `--rollouts-per-task 20` trains a
single-rollout agent for 100,000 rollout attempts: 20 rollout attempts for each
of the 5000 selected tasks.

```bash
python scripts/train.py --algo q_learning --rollouts-per-task 20
```

Plot aggregate training curves:

```bash
python scripts/plot_training_metrics.py \
  --run-dir <exact-run-directory>
```

Plot DNN training histories for a dataset into one image. When validation
metrics are available, the plot includes train, `val`, `val-same`,
`val-natural`, and greedy train-evaluation curves:

```bash
python scripts/summarize_training_runs.py --dataset v2_dataset_5000x500x500_t5_seed42
```

Greedy train-evaluation points are read from `validation_metrics.csv` rows with
split `train`, `train_greedy`, or `greedy_train`.
Subplot titles use short score labels (`t`, `v`, `vs`, `tg`) and red
`INCOMPLETE` badges mark runs that cannot be confirmed complete from
`training_summary.json`.

The command also writes separate training-history plots for path efficiency
and success rate by default. Pass `--metric` to replace the path-efficiency
plot with another supported metric. The memory-intensive optimal path-length
diagnostic is opt-in with `--include-optimal-path-length`. The
`optimal_path_length_summary.png` plot shows the observed optimal-path-length
distribution and the corresponding mean success rate and path efficiency for
each length in the raw training rollouts.

The plot shows separate rows for dataset-epoch mean rollout return, success
rate, env steps per rollout, and, for TD methods, dataset-epoch mean absolute TD
error. Success rate is the mean of the per-rollout `success` flag, so it is the
fraction of rollout attempts in that dataset epoch where the agent reached the
goal. Columns plot each metric against dataset epoch and cumulative env steps.
New metrics files also include `internal_updates`, which adds a cumulative
internal-update column.

Training writes a manifest-backed run directory containing `run.json`,
`metrics.csv`, `training_state.pt`, a `checkpoint.pkl` for tabular algorithms
or `checkpoint.pt` for neural algorithms, and any requested plots. A fresh
invocation creates a new run automatically. `--resume` continues one exact
run named by `--run-dir`; `--overwrite` deliberately replaces artifacts in
that exact run directory. There is no interactive run-selection mode.
Pass `--resume` to restore
`training_state.pt`, including model, optimizer, sampler, RNG, counter,
pending-metric, and validation state. When restoring full training state,
omitted run-identity arguments such as the
dataset, seed, rollout budget, batch shape, and validation settings default to
the values recorded in `training_state.pt`; explicit incompatible values are
rejected by the metadata check. Explicit future-run settings such as a larger
rollout budget, validation cadence, validation episode sampling, and
early-stopping thresholds can override the stored values.
Pass `--retroactive-early-stop` with `--resume` to allow
early-stopping patience and min-delta to differ from the stored state, replay
the existing `validation_metrics.csv`, and stop immediately when that history
already satisfies the requested early-stopping rule. This mode changes the
resume decision; it does not rewind model weights to an earlier epoch.
For transfer learning or fine-tuning on a new dataset, pass a neural checkpoint
with `--init-checkpoint`. This loads only the model weights from that exact
checkpoint path and starts fresh optimizer, replay, sampler, RNG, and progress
state for the new dataset. Its recorded tuned configuration is reused by
default, while the entropy coefficient starts fresh from that configuration
unless explicitly overridden by a CLI hyperparameter. The source and target
algorithm, maze dimensions,
action count, and encoder settings must be compatible; encoder settings are
inherited from the source checkpoint unless explicitly supplied. For example,
to fine-tune a PPO checkpoint from a v3 dataset on v4:

```bash
python scripts/train.py --algo ppo \
  --dataset data/datasets/v4 \
  --init-checkpoint <v3-run-directory>/best_checkpoint.pt
```

Fine-tuning is stored under the target dataset's `finetuning` phase, separate
from fresh training. The manifest records the source checkpoint, so a model
derived from a v3 checkpoint is identified by its own run rather than by a
version suffix such as `v3.1`.

Neural training also records initialization performance at dataset epoch `0`
in `validation_metrics.csv`, using greedy rollouts on the training and
validation splits before the first gradient update. The exact initialization
model is saved in `training_state.pt`. When an older run is resumed, the
recorded initialization checkpoint or a seeded reconstruction is used when
available; reconstruction is reported as best-effort.

When resuming a run, `--init-checkpoint` is optional. If supplied, it must be
the same checkpoint path recorded when the run was started; the full training
state is restored, so the checkpoint weights are not loaded again. A different
path is rejected as a training-configuration mismatch. Use `--resume` when the
goal is to continue the original run with its complete training state.
Training prints completed task-selection-pass progress by default, including
training-set mean path efficiency and success rate. When validation datasets are
enabled, validation progress also prints mean path efficiency and success rate.
Pass `--no-progress` to hide those training progress messages. Hyperparameter
tuning child runs show the same compact training and validation progress so
sweeps can be monitored with the same metrics as training.

Training enables deterministic Torch algorithms, disables cuDNN benchmarking and
TF32, and configures cuBLAS workspace determinism before importing Torch. This
targets repeatable neural training for the same code, dataset, arguments,
hardware, drivers, and library versions.

Training does not write TensorBoard logs by default. When `--tensorboard` is
enabled, logs are written to `<run directory>/tensorboard`. Open the latest
event file for one algorithm with:

```bash
python scripts/open_tensorboard.py --run-dir <exact-run-directory>
```

When `--logdir` and `--run-dir` are omitted, the launcher selects the latest
complete manifest-backed training run for the requested algorithm.

By default, the launcher shows only the newest
`events.out.tfevents.<timestamp>.<host>.<pid>.<index>` file in the log
directory so older event files from previous runs are not overlaid. Pass
`--event-file <path>` to open a specific event file, or `--all-events` to load
every event file in the log directory.

Use `--tensorboard` to enable event logs, or `--tensorboard-dir` to choose
another log directory.

Neural-agent hyperparameters can be passed directly to training, for example:

```bash
python scripts/train.py --algo dqn --rollouts-per-task 20 --learning-rate 0.0001 --batch-size 64 --epsilon-decay 0.999
```

Neural agents use the original two-convolution encoder by default. A residual
encoder can be selected explicitly; `--residual-layers` controls the number of
residual blocks and defaults to 2. Encoder design can also be configured with
`--kernel-size`, `--base-channels`, `--channel-multiplier`, `--conv-depth`, and
`--feature-dim`:

```bash
python scripts/train.py --algo ppo --network-architecture residual --residual-layers 2
```

The selected architecture is stored in checkpoints and training state, so
evaluation and resume automatically reconstruct the matching encoder.
Each architecture has its own model-variant directory; for example, baseline
and residual PPO runs are stored under `ppo/cnn-baseline` and
`ppo/cnn-residual-l<N>`. The selected architecture and depth are recorded in
the manifest, checkpoints, and training state.

For DNN agents, `--task-batch-size` controls how many distinct tasks are
sampled for a training round, and `--rollout-group-size` controls how many
rollouts are generated per selected task. Defaults are `task_batch_size=16` for
`reinforce`, `a2c`, and `grpo`, `64` for `ppo`, and `1` for `dqn`.
`rollout_group_size` defaults to `1` for older DNN agents and `8` for `grpo`.
The old `--rollout-episodes` and `--group-size` flags remain accepted aliases
for `--task-batch-size` and `--rollout-group-size`.
See `docs/rollout_budget_terms.md` for the full vocabulary and per-agent
schematics.

TensorBoard logs include aggregate rollout metrics plus update diagnostics when
the algorithm provides them. Neural policy methods log total loss, policy loss,
value loss, entropy, return targets, advantages, and value predictions; `ppo`
also logs approximate KL and clip fraction. `dqn` logs loss, replay size, mean
selected Q-value, and max Q-value.

TensorBoard scalar tags are grouped by the x-axis they use:

- `by_rollout/...`: one point per rollout attempt, with TensorBoard step equal
  to the rollout number.
- `by_transition/...`: one point per rollout attempt, with TensorBoard step equal to
  cumulative environment transitions.
- `by_dataset_epoch/...`: one aggregate point per completed task-coverage pass,
  with TensorBoard step equal to dataset epoch number.
- `by_training_round/...`: one aggregate point per collect/sample-and-optimize
  cycle, with TensorBoard step equal to training round number.
- `by_optimization_epoch/...`: one aggregate point per optimization pass over
  the current training pool, with TensorBoard step equal to cumulative
  optimization epoch number.

Rollout collection uses a hierarchical sampler over the tasks that remain
unseen in the current dataset epoch. It samples layouts roughly uniformly among
layouts that still have unseen tasks, then samples one unseen task uniformly
within the selected layout. A task cannot repeat within the same dataset epoch,
including across rollout collections. When all selected tasks have appeared
once, the next dataset epoch starts and tasks become eligible again.

Policy-gradient agents update from task batches instead of one rollout at a
time. `reinforce` and `a2c` collect 16 distinct tasks per training round, while
`ppo` collects 64. With the default `rollout_group_size=1`, each selected task
corresponds to one rollout. All three compute returns/advantages while
trajectories are intact, then shuffle collected transitions into minibatches of
64 for optimization. `ppo` trains for 4 optimization epochs per training round.
`a2c` and `ppo` bootstrap from time-limit truncations and stop bootstrapping
only at true task termination. `reinforce` uses Monte Carlo returns from
observed rewards only, so truncated rollouts receive no additional terminal
reward.
`reinforce` starts with an entropy coefficient of `0.05`, decays it by `0.9995`
after each rollout update, and keeps a `0.01` floor to reduce early policy
collapse. `a2c` uses a smaller default learning rate of `1e-4`, starts with a
stronger entropy coefficient of `0.10`, decays it by `0.9998`, and keeps a
`0.03` floor to resist the low-entropy wall-collision plateau seen in early
runs.

`dqn` also uses a minibatch size of 64, a neural learning rate of `3e-4`, and a
replay buffer sized to about 64 max-length episodes. It starts updates after a
1,000-transition replay warmup rather than waiting for the buffer to fill. By
default, DQN trains once per `batch_size` observed environment transitions, so
the replay samples processed per environment step roughly match one-pass
policy-gradient minibatching. Pass `--train-frequency 4` for a more standard
Atari-style DQN cadence or `--train-frequency 1` to restore one replay update
per observed transition.

## DNN Hyperparameter Tuning

Tune neural agents with randomized search over standard RL knobs such as
learning rate, discount factor, entropy regularization, PPO clipping, PPO
optimization epochs per training round, task batch size, rollout group size,
DQN replay warmup, minibatch size, and target-network update cadence. The tuner
optimizes validation mean path efficiency across all evaluated tasks.

Generate datasets first:

```bash
python scripts/generate_dataset.py --train-mazes 200 --validation-mazes 50 --test-mazes 50 --tasks-per-maze 5
```

Training and tuning splits are stored together in one dataset bundle, so a
single generated directory is the source of truth for both workflows. Dataset
directories are named from the split sizes, task count, seed, and (when
enabled) stratification settings:

```bash
python scripts/generate_dataset.py --train-mazes 5000 --validation-mazes 500 --test-mazes 500 --tasks-per-maze 5
```

Without `--output-dir`, the current dataset tiers are versioned under
`data/datasets`: the 2,000-layout ordinary tier uses
`v1_dataset_<train>x<validation>x<test>_t<tasks>_seed<seed>`, the 5,000-layout
ordinary tier uses `v2_dataset_<train>x<validation>x<test>_t<tasks>_seed<seed>`,
and the 5,000-layout stratified tier uses the corresponding `v3_dataset_`
prefix. Stratified datasets append
`_stratified_s<short>_m<medium>_l<long>_dedupe<threshold>`.

For example, the bundle
`v3_dataset_5000x500x500_t5_seed42_stratified_s00_m60_l40_dedupe050` contains:

```text
data/datasets/<dataset>/
├── train.npz                 # ordinary training layouts
├── train_tune.npz            # tuning subset of training layouts
├── validation.npz            # ordinary filtered validation layouts
├── validation_tune.npz       # tuning subset of validation layouts
├── same_layout_new_goals.npz
├── validation_natural.npz
├── test.npz
├── test_natural.npz
└── metadata.json
```

Then tune against the pre-generated dataset bundle:

```bash
python scripts/tune_dnn.py --algo ppo --dataset v3_dataset_5000x500x500_t5_seed42_stratified_s00_m60_l40_dedupe050
```

The tuner requires an explicit dataset or split paths. With a dataset
name, it reads `data/datasets/<dataset>/train_tune.npz`,
`validation_tune.npz`, and, when present, `validation_natural.npz`, samples
20 hyperparameter
combinations with Optuna's TPE sampler and a 200 rollouts-per-task maximum
budget per combination, stores per-combination trial directories under the
matching
`runs/dnn/<dataset>/tuning/trials`, with each child run stored under
`trial_<n>/<algorithm>/<model-variant>/run`, evaluates every
validation task, appends `tuning_results.csv`, and writes the current best
combination to `best_config.json`. Pass `--tensorboard` to write
per-combination TensorBoard event logs during tuning. It also writes
`tuning_configs/<algorithm>.json`, which records each algorithm's tuning
arguments and effective search space for controlled resumes. Pass
`--output-dir` only when you need an explicit save-location override, or
`--experiment-name` to derive the output directory from dataset metadata. Pass
`--hyperparameter-combinations` to change the number of sampled combinations,
or pass
`--search-space path/to/search_space.json` to override the default search space.
The default search space jointly tunes `network_architecture` (`baseline` or
`residual`), kernel size, channel width and growth, feature dimension, and
model depth. `conv_depth` applies to baseline encoders, while
`residual_layers` applies to residual encoders; irrelevant branch-specific
parameters are omitted from that trial. Pooling is not tuned and remains
disabled. Define the full search space before starting a sweep so later
`--resume` runs reuse the stored dimensions.
Optuna's TPE sampler is the default. From the repository root, install the
local package extra with `python -m pip install -e '.[tuning]'`, or install
Optuna directly with `python -m pip install optuna`. Use
`--sampler random` when a seeded random sweep is preferred; `--optuna` remains
an explicit alias for the default Optuna sampler.
If a sweep is interrupted, rerun the same command with `--resume`. Pass `--resume` to
skip completed hyperparameter combinations recorded in `tuning_results.csv`, recover
finished combination directories that were interrupted before their result row
was appended, and rerun only incomplete combinations with the same sampled seed
and hyperparameters. Incomplete child training runs restore their saved
`training_state.pt` when one exists. When `--resume` finds the
algorithm's stored tuning config, it ignores new conflicting tuning arguments
and continues with the stored arguments, including the combination count,
rollout budget, datasets, seed, validation settings, and search space. If
tuning history exists for that algorithm without a stored config, resume stops
instead of guessing the old arguments.

Keep `--rollouts-per-task` as the training budget for comparable combinations.
Increasing it usually improves final performance but also changes compute cost,
so it is best treated as a generous fixed maximum budget for the sweep. The
tuner requires `train_tune.npz` and `validation_tune.npz` in the same
bundle and uses them as `train-tune` and `val-tune` for child-run training,
evaluation, early stopping, and combination selection. Tuning disables
`train-greedy`, `val-same`, and `val-natural` by default; `--train-greedy`, an
explicit `--same-layout-dataset`, or an explicit `--natural-validation-dataset`
can re-enable them. When resuming an older tuning run, pass
`--no-train-greedy --disable-same-layout --disable-natural-validation` to
override its stored settings; these disable options are propagated to resumed
child training processes so stored validation metadata cannot re-enable them.
It saves each combination's
`best_checkpoint.pt` and leaves the ordinary `checkpoint.pt` as the training
state. Each child run also has its own `run.json` manifest.

After tuning, train a longer final run from the stored best hyperparameter
combination instead of copying values by hand. `--dataset` may name a bundle
under `data/datasets` or point at a dataset directory; training then uses its
`train.npz`, `validation.npz`, `same_layout_new_goals.npz`, and
`validation_natural.npz` files and writes
under the matching canonical run tree:

```bash
python scripts/train.py --algo ppo --dataset v3_dataset_5000x500x500_t5_seed42_stratified_s00_m60_l40_dedupe050 --rollouts-per-task 1000
```

`--best-config` reads
`runs/dnn/<dataset>/tuning/best_config_<algorithm>.json` when `--dataset` names
a bundle.
With a dataset bundle, training writes to
`runs/<backend>/<dataset>/<phase>/<algorithm>/<model-variant>/<run-id>`.
Fresh training uses the `training` phase; `--init-checkpoint` uses the
`finetuning` phase. The run ID is timestamped and unique, while `--run-name`
adds a readable suffix. With `--experiment-name`, training reads the dataset
metadata and uses the established versioned dataset name in the same layout.
Explicit training flags still override loaded values.

Training writes `validation_metrics.png` beside `validation_metrics.csv`; the
plot overlays greedy train-evaluation, `val`, `val-same`, and `val-natural`
performance when those splits are available. Tuning and
training progress logs show combination percentages and task-selection-pass
percentages at validation checks.

Summarize completed DNN sweeps across agents with:

```bash
python scripts/summarize_tuning_runs.py --dataset v3_dataset_5000x500x500_t5_seed42_stratified_s00_m60_l40_dedupe050
```

The command writes
`mean_path_efficiency_best_trial_training_history_summary.png`, a single
subplot summary of the best validation trial for each agent, and one
`<algorithm>_validation_metrics_trials.png` grid per neural agent containing
per-trial `val`, `val-same`, and `val-natural` curves overlaid with the
matching validation-aligned training curve on a dataset-epoch x-axis when
`metrics.csv` is available.
Trial subplot titles show performance at the validation-selected checkpoint and
use short score labels (`t`, `v`, `vs`, `vn`). Red `INCOMPLETE` badges mark unfinished
trials or missing grid slots when they cannot be confirmed complete from
`training_summary.json`. The best validation score for that agent is
highlighted, including ties. DNN summary grids use a single 5x4 sheet with
display-safe dimensions and extra row height so 20-trial sweeps fit in one
readable overview, and bounded metrics use a fixed 0-to-1 y scale so trials
remain directly comparable. The command also writes
`<algorithm>_mean_path_efficiency_parallel_coordinates.png` plots that place
each trial's numeric hyperparameters and validation score on shared parallel
axes, with better scores drawn in brighter colors and the best trial(s)
emphasized.

New validation CSVs include `weighted_path_success` and
`weighted_path_efficiency`; older CSVs remain readable, but those metrics are
available only when present in the source validation CSV.

Early stopping defaults to `--early-stopping-patience 35` with
`--early-stopping-min-delta 0.0`, and the same stopping rule applies to every
combination. Because patience and maximum budget can interact with learning
rate and other dynamics, inspect `validation_metrics.csv` and
`training_summary.json` after a sweep to check whether the selected combination
was limited by the stopping rule or by the maximum budget. Use
`--evaluate-best-on-test` only after tuning to score the best
validation-selected checkpoint on the filtered/stratified `test.npz`.
When the bundle contains `test_natural.npz`, the same command also writes a
separate `best_test_natural_evaluation.csv` generalization report.

The patience value is expressed in rollout-equivalent units. For GRPO, the
trainer applies `ceil(early_stopping_patience / rollout_group_size)` validation
checks, so grouped trials receive comparable patience even though each check
covers multiple rollouts per task.

Neural checkpoints for `dqn`, `a2c`, and `ppo` include model snapshots using the
same epoch schedule as tabular Q-table snapshots. Evaluation renders `dqn`
snapshot Q-value frames and videos under `q_value_plots`; `a2c` and `ppo`
snapshot state-value frames and videos are written under `v_value_plots`.

Training also writes `task_training_metrics.png`, which uses the same metric
subplots but draws one line per task. It also writes
`task_training_metrics.html`, a self-contained interactive version with task
filters for comparing selected tasks when the static lines overlap. Rolling
means are disabled by default; pass `--rolling-window 10` to add the rolling
mean to the aggregate plot. Training curves use dataset epoch as their primary
x-axis; cumulative environment steps and internal updates remain available as
additional views.

Evaluation does not write training plots, value plots, or rollout animations
by default. Pass `--plot`, `--q-plots`, or `--rollout-animations` to enable
those outputs. When enabled, evaluation writes the training plot when it can
find `metrics.csv` next to the checkpoint. Without `--checkpoint`, evaluation
selects the latest complete manifest-backed training run for the requested
algorithm and dataset. Selection is by manifest and completion status, not by
a baseline/residual fallback:

```bash
python scripts/evaluate.py --algo q_learning \
  --dataset data/datasets/<dataset>/train.npz
```

By default, evaluation runs every task in the dataset exactly once with a fixed
seed for deterministic tie-breaking. For `validation.npz`, evaluation also
looks for a sibling `same_layout_new_goals.npz` split. Pass
`--rollout-animations` to render rollout videos for the `val` and `val-same`
views when MP4 support is installed. Use `--best-trial` to evaluate the best
checkpoint recorded in the selected dataset bundle's
`runs/dnn/<dataset>/tuning/tuning_results.csv`.
For alternate evaluation plans, use `--episodes N` to sample random tasks,
`--fixed-index I` to repeat one task, or `--all-tasks` to request the default
all-task pass explicitly.

Training skips all training-metric plots by default to avoid large memory
spikes on long runs. Pass `--plot` to write the plots inside that run
directory. Use `--plot-output`,
`--task-plot-output`, and `--task-html-output` to choose different paths.

For tabular checkpoints trained with the current script, evaluation also writes
Q-value maze plots from evenly spaced training snapshots:

```bash
python scripts/evaluate.py --algo q_learning \
  --checkpoint <exact-run-directory>/checkpoint.pkl \
  --dataset data/datasets/<dataset>/train.npz
```

By default, training stores 101 Q-table snapshots in the checkpoint, starting at
epoch 1 and ending at the final epoch. Use `--q-snapshot-count 11` for a smaller
set. Evaluation saves Q-value plots under
`q_value_plots/task_XXXXX/frames/snapshot_XXX.png` inside the selected run for the tasks
visited during evaluation, and writes
`q_value_plots/task_XXXXX/task_XXXXX_q_values.mp4` beside the
`frames` directory when MP4 support is installed. The plot title still shows the
actual epoch. Use `--no-q-videos` to skip MP4s, or `--q-plots` to opt into
Q/state-value plots. They are disabled by default.

Open an existing task video with:

```bash
python scripts/open_q_video.py --algo q_learning --task-index 0 \
  --run-dir <exact-run-directory>
```

## Artifact releases

### Run layout migration

Run artifacts are now stored as
`runs/<backend>/<dataset>/<phase>/<algorithm>/<model-variant>/<run-id>` and
are selected through `run.json` manifests. Existing flat directories are not
read by runtime tools. Inspect a one-time migration plan with:

```bash
python scripts/migrate_runs.py \
  --runs-root runs \
  --tabular-dataset-name legacy_tabular_reference
```

Review the listed moves, then add `--apply` to move the artifacts and write
manifests. The tabular dataset name is required because the old tabular layout
did not record which dataset produced its checkpoint.

Versioned datasets and complete best checkpoints can be inventoried and packed
into GitHub-ready archives. See [docs/artifact_releases.md](docs/artifact_releases.md)
for the release policy, checksums, and fine-tuning commands:

```bash
python scripts/release_artifacts.py inventory
python scripts/release_artifacts.py export --version v3
```
