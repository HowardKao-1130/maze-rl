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
