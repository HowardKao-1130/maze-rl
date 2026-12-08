# Maze RL

This context defines the benchmark language for maze-navigation reinforcement
learning experiments.

## Language

**Layout**:
A wall grid that defines which cells are traversable.
_Avoid_: Maze when referring only to the wall grid

**Task**:
A navigation problem consisting of one layout, one start position, and one goal
position.
_Avoid_: Maze when referring to a full start-to-goal problem

**Start Position**:
The cell where an episode begins for a task.
_Avoid_: Current position

**Current Position**:
The cell occupied by the agent at a specific step of an episode.
_Avoid_: Start position

**Layout Cell Change**:
A change to one or more cells in a layout's wall grid, such as adding or
removing walls. It does not change the task's start or goal positions.
_Avoid_: Start displacement

**Start Position Displacement**:
The difference between the initial start positions of two tasks, measured in
Manhattan grid-cell distance. It is distinct from the agent's Current Position
during an episode.
_Avoid_: Layout cell change

**Endpoint Reversal**:
A task transformation that swaps its Start Position and Goal Position.

**D4 Layout Equivalence**:
Equivalence between layouts under rotations and reflections, with task
positions transformed along with the layout.

**Failure-Record Suppression**:
Avoiding a repeated failure-log record for the same exact layout, unordered
endpoint pair, agent, and model version.

**Layout-Family Grouping**:
Grouping tasks whose layouts are D4-equivalent, without claiming that their
ordered tasks or failure records are identical.

**Task-Diversity Filtering**:
Selecting tasks using shortest-path similarity, such as the within-layout,
difficulty-bucket path-Jaccard rule used by stratified generation.

**Duplicate Audit**:
A read-only report of exact, D4-equivalent, and near layout matches. It does
not remove data or change task identity.

**Seen Task**:
A task that was available during training.
_Avoid_: Seen maze

**Same-Layout New-Goal Task**:
A held-out task that uses a training layout with a different valid start/goal
pair.
_Avoid_: Validation maze

**Unseen Layout**:
A layout that was not available during training.
_Avoid_: Unseen task when the distinction matters

**Episode Return**:
The cumulative reward collected over one episode.
_Avoid_: Reward when referring to a full episode total

**TD Error**:
The temporal-difference update residual produced by a TD learning step.
_Avoid_: Loss when referring to tabular TD updates

**Expected Pairwise Directed Path Similarity**:
The mean directed edge-Jaccard similarity over independently paired shortest
paths for two tasks.
_Avoid_: Directed weighted Jaccard when referring to this task-level metric

**Within-Bucket Deduplication**:
Path similarity is constrained independently among tasks in the same layout
and difficulty bucket.
_Avoid_: Cross-bucket deduplication when this scope is intended

**Fixed Per-Layout Bucket Quotas**:
Each filtered stratified layout starts with the same bucket assignment derived
from the configured per-layout task budget. Layouts that cannot satisfy that
assignment under the deduplication search are rejected; task quotas are not
transferred between layouts.

**Filtered/Stratified Validation (`val`)**:
The primary validation split, generated with the same layout-capacity filter,
difficulty quotas, and within-bucket task deduplication as training.
_Avoid_: Natural validation when referring to this split

**Tuning Validation (`val-tune`)**:
A smaller validation split generated through the same path as `val` (filtered
and stratified when `--stratify` is enabled), containing one fifth of the
requested validation layouts (rounded up, with at least one layout). It is
used only as the automatic objective and early stopping split for
hyperparameter-tuning child runs; ordinary training does not load it.

**Same-Layout Validation (`val-same`)**:
Randomly selected held-out tasks on layouts seen during training.
_Avoid_: Validation layout when referring to this split

**Natural Validation (`val-natural`)**:
Randomly selected tasks on independently generated layouts that follow the
ordinary natural layout-generation process.
_Avoid_: Filtered validation when referring to this split

**Filtered/Stratified Test (`test`)** and **Natural Test (`test-natural`)**:
The held-out counterparts of `val` and `val-natural`, respectively. Neither is
used for tuning or early stopping.

**Same-Family Early-Stopping Validation (`es-same-family`)**:
A development split whose families also occur in training, but whose exact
tasks and augmentation groups are held out from training. It may be used for
checkpoint selection and early stopping, but it is not evidence of
generalization to unseen layouts.

**Dataset**:
An immutable bundle of named splits and metadata, identified by its `vN` or
descriptive dataset name. Dataset identity is independent of model and run
identity.

**Training Phase**:
Fresh model training from architecture initialization, stored under the
`training` phase.

**Fine-Tuning Phase**:
New training initialized from a checkpoint, stored under the `finetuning`
phase. Fine-tuning is a new run and does not modify its source run.

**Model Variant**:
The architecture identity within an algorithm, such as `cnn-baseline` or
`cnn-residual-l4`. Future recurrent, GNN, or memory experiments should add
explicit variants here rather than overload an existing variant name.

**Run**:
One concrete invocation with its own directory and `run.json` manifest. A run
records its dataset, phase, algorithm, model variant, initialization source,
status, and artifacts. `vN` names datasets; it does not name training runs or
fine-tuning lineages.
