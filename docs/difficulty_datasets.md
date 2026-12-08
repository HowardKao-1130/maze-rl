# Difficulty-controlled datasets

The repository uses two related task-difficulty measurements:

- Optimal path length is the shortest traversable-path length from start to
  goal.
- Goal-opposing steps measure obstacle-induced movement away from the goal:

  ```text
  opposing_steps = (optimal_path_length - Manhattan(start, goal)) / 2
  ```

Every shortest path for the same task has the same opposing-step count. A
toward step reduces Manhattan distance by one and an opposing step increases
it by one, so the count is determined by the path length and endpoint
distance, even when multiple optimal paths exist.

For cross-version comparisons, retain both forms:

```text
opposing_steps       # unnormalized, actual away moves
opposing_steps / L   # normalized fraction of the optimal path
```

The raw count is the most direct measure of maze-induced detour complexity.
The normalized fraction should be reported alongside it because v4 tasks are
substantially longer than v1–v3 tasks; raw counts alone therefore mix
detour complexity with path length.

## Reproduced training summaries

These values use the training split. v1 and v2 are reproduced from their
seeded generator configurations, v3 is read from the released [`artifact-v3`
bundle](https://github.com/HowardKao-1130/maze-rl/releases/tag/artifact-v3),
and v4 values are measured from the local handcrafted bundles.

| Dataset | Tasks | Mean optimal path | Mean opposing steps | Mean opposing fraction |
| --- | ---: | ---: | ---: | ---: |
| v1 | 10,000 | 9.0929 | 0.7001 | 5.81% |
| v2 | 25,000 | 9.15868 | 0.71908 | 5.87% |
| v3 | 25,000 | 11.94212 | 1.10772 | 7.44% |
| v4 handcrafted augmented | 31,848 | 31.17257 | 10.23461 | 30.00% |
| v4 handcrafted mixed-es | 31,243 | 31.22728 | 10.33921 | 30.34% |

The normalized column is the unweighted mean of the per-task fractions. For
an aggregate path-step ratio, use total opposing steps divided by total
optimal path steps; that gives 7.70%, 7.85%, 9.28%, 32.83%, and 33.11%
respectively.

The following is the raw opposing-step distribution for the same training
splits. Values are percentages of tasks; the final column is open-ended.

| Dataset | 0 | 1 | 2 | 3–5 | 6–10 | 11–15 | 16+ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v1 | 63.9% | 20.7% | 7.6% | 6.2% | 1.5% | 0.1% | 0.0% |
| v2 | 64.0% | 20.2% | 7.4% | 6.6% | 1.7% | 0.1% | 0.0% |
| v3 | 55.3% | 19.3% | 8.8% | 12.8% | 3.6% | 0.1% | 0.0% |
| v4 handcrafted augmented | 4.7% | 3.4% | 4.5% | 13.3% | 30.2% | 24.0% | 19.8% |
| v4 handcrafted mixed-es | 4.5% | 3.1% | 4.3% | 13.5% | 30.7% | 23.6% | 20.3% |

## Generate arbitrary opposing-step buckets

Use `scripts/generate_difficulty_dataset.py`. Bucket labels support exact
values (`0`), closed ranges (`1-2`), and open upper ranges (`11+`). Quotas
are exact task counts, applied independently to each split:

```bash
python scripts/generate_difficulty_dataset.py \
  --output-dir data/datasets/opposing_step_buckets \
  --train-bucket-quotas '0=6000,1-2=2000,3-5=1500,6+=500' \
  --validation-bucket-quotas '0=600,1-2=200,3-5=150,6+=50' \
  --test-bucket-quotas '0=600,1-2=200,3-5=150,6+=50' \
  --tasks-per-layout 5 \
  --seed 42
```

The generated split files contain the standard maze/task arrays plus
`optimal_path_lengths`, `opposing_steps`, `opposing_fractions`, and
`difficulty_buckets`. `metadata.json` records the requested quotas, achieved
counts, raw and normalized means, and generation attempts. The generator
accepts up to `--tasks-per-layout` tasks from each accepted layout, so global
quotas are exact but individual layouts may contribute fewer tasks.

## Constructive generation

For exact backbone-controlled tasks, use constructive mode. It samples an
opposing-step value within the requested bucket, chooses a compatible
Manhattan distance, constructs a self-avoiding backbone with
`L = D + 2*opposing_steps`, and then decorates non-backbone cells. Every
decoration is retained only when BFS confirms that the optimal path length is
unchanged.

Constructive mode currently emits one task per layout. It supports both
independent fragment proposals and connected region proposals:

```bash
python scripts/generate_difficulty_dataset.py \
  --generation-mode constructive \
  --output-dir data/datasets/constructive_opposing_steps \
  --train-bucket-quotas '0=100,1-2=100,3-5=100,6+=100' \
  --validation-bucket-quotas '0=20,1-2=20,3-5=20,6+=20' \
  --test-bucket-quotas '0=20,1-2=20,3-5=20,6+=20' \
  --tasks-per-layout 1 \
  --decoration-mode both \
  --decoration-open-probability 0.25 \
  --region-growth-probability 0.35 \
  --seed 42
```

`independent` is useful for scattered wall fragments; `regions` creates
connected side areas and detours; `both` applies both decoration families.
Completed layouts are deduplicated using their D4-canonical layout identity.

Constructive generation reports two progress phases. During catalog building,
messages show the current bucket, opposing-step value, and Manhattan distance
being attempted. During task generation, messages show accepted layouts,
accepted tasks, and remaining quota per bucket. The catalog phase can take
longer for larger grids or broad buckets because it verifies candidate `(O, D)`
pairs before sampling them.

## Certified 11x11 optimization bound

The repository includes the `OPTIMAL` CP-SAT certificate in
`data/optimized/max_opposing.json` for the induced-path model on an 11x11
grid:

| Quantity | Certified/result value |
| --- | ---: |
| Joint objective upper bound | 150 |
| Opposing steps at the reported optimum | 36 |
| Path length at the reported optimum | 76 |

For this model,

```text
objective = optimal_path_length + 2 + 2 * opposing_steps
```

and the Manhattan distance is at least one. Therefore any task with
`opposing_steps >= 37` would have objective at least 151. In particular,
`path_length=76, opposing_steps=37` would require objective 152 and is
infeasible under these constraints. Constructive 11x11 generation now uses
this certified objective bound to avoid searching those candidates; other
grid sizes retain the generic combinatorial bounds.

The reported path length 76 is the path length of the joint optimum. The
`maximize-opposing` certificate alone does not prove that 76 is the maximum
possible path length independent of opposing steps. That stronger claim
requires a separate `maximize-steps` run with solver status `OPTIMAL`.

## Optimize one task manually

For a globally optimized single layout, install the optional optimizer
dependency and run `scripts/optimize_maze.py`:

```bash
pip install -e '.[optimizer]'

python scripts/optimize_maze.py \
  --mode maximize-opposing \
  --height 11 \
  --width 11 \
  --time-limit 600 \
  --workers 8 \
  --output data/optimized/max_opposing.npz
```

Other modes are `maximize-steps` and `exact`. Exact mode requires both a
path length and opposing-step target:

```bash
python scripts/optimize_maze.py \
  --mode exact \
  --path-length 20 \
  --opposing-steps 8 \
  --time-limit 120 \
  --output data/optimized/path20_opposing8.npz
```

The optimizer starts with every non-path cell as a wall, prints an ASCII
layout, and optionally writes a standard one-task `.npz` bundle plus adjacent
JSON metadata. With multiple workers the search is faster but not bit-for-bit
deterministic; use `--workers 1 --seed N --no-randomize-search` for the most
reproducible run.
