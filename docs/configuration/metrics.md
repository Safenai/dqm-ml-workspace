### 2.5 Metrics Processors

Metrics processors take a **Sample Selection** and compute a **Metric** aggregated over all samples.

Metrics are computed in two modes depending on the number of **Sample Selections**:

- **Per-Selection**: when there is a single selection, metrics compute statistics on that data alone
- **Delta (Pairwise)**: when there are 2+ selections, some metrics compute pairwise comparisons between all selection pairs

| Metric | Per-Selection | Delta (Pairwise) |
|--------|---------------|------------------|
| Completeness | ✓ | |
| Representativeness | ✓ | |
| Diversity | ✓ | |
| Distribution | ✓ | |

#### Completeness

Detects missing/null values in scalar columns.

```yaml
metrics:
  processors:
    - name: null_check
      type: completeness
      columns:
        input: ["age", "income", "email"]
      include_per_column: true
      include_overall: true
      include_metadata: false
```

Parameters:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `include_per_column` | `true` | Emit per-column completeness scores |
| `include_overall` | `true` | Emit overall completeness score |
| `include_metadata` | `false` | Include null-count metadata |

> See [Completeness](../metrics/completeness.md) for interpretation thresholds and use cases.

> **💡 Runnable example:** See [../../examples/scenario/completeness.md](../../examples/scenario/completeness.md) for this metric in a complete pipeline.

#### Representativeness

Measures how well a column's distribution matches a target distribution.

```yaml
metrics:
  processors:
    - name: repr_check
      type: representativeness
      columns:
        input: ["feature_x", "feature_y"]
      metrics: [chi-square, grte, kolmogorov-smirnov, shannon-entropy]
      alpha: 0.05                       # significance level for chi-square and KS
      epsilon: 1e-9                     # division-by-zero prevention
      distribution: normal              # target distribution: normal, uniform, or custom (see below)
      mean_std_estimation: from_all_data  # how mean/std are estimated: from_all_data (default), from_first_batch, per_batch, user_provided
      expected_counts_method: cdf       # expected bin counts: cdf (exact) or monte_carlo (stochastic, invalid chi-square p-values)
      # distribution_params:            # per-column mean/std, read only with mean_std_estimation: user_provided
      #   - column: feature_x
      #     mean: 0.0
      #     std: 1.0
      #   - column: feature_y
      #     mean: 0.0
      #     std: 1.0
      interpretation:
        follows_distribution: "fits target"
        does_not_follow_distribution: "diverges from target"
        high_diversity: "varied"
        low_diversity: "uniform"
        high_representativeness: "representative"
        low_representativeness: "under-represented"
      histogram:
        bins: 10
      shannon:
        threshold: 2.0                  # high/low diversity threshold
      grte:
        threshold: 0.5                  # high/low representativeness threshold
        scaling_factor: -2.0
      ks:
        sample_size: 500                # max samples per batch
        min_sample_size: 50             # min samples per batch
        sample_divisor: 20              # fraction divisor
```

A label left out of `interpretation` keeps its identifier
(`follows_distribution`, `high_diversity`, …), as when the block is absent.
With `mean_std_estimation: per_batch`, each batch is compared with the target
around its own mean/std (min/max for `uniform`): a drift of the mean across
batches is not detected. Keep `expected_counts_method: cdf` (the default):
`monte_carlo` draws its expected counts at random, and its chi-square p-values
are not valid (about half of the datasets that follow the target are flagged
at `alpha` 0.05; see
[Representativeness](../metrics/representativeness.md#expected_counts_method-optional-default-cdf)).

To compare against a reference histogram instead of a theoretical
distribution, set `distribution: custom` and copy the edges and counts of
each column from the output of a [Distribution](../metrics/distribution.md)
processor under `reference`:

```yaml
metrics:
  processors:
    - name: repr_check
      type: representativeness
      columns:
        input: ["age"]
      distribution: custom                  # compare against reference histograms
      reference:                            # copied from the Distribution output
        - column: age
          edges: [18.0, 30.0, 42.0, 54.0, 66.0, 80.0]
          counts: [120, 340, 310, 160, 70]
      # default metrics with custom: chi-square, grte, shannon-entropy
```

| `reference` field | Description |
|---|---|
| `column` | Compared column; every compared column needs one entry, and every entry must be a compared column |
| `edges` | Bin edges, finite and strictly increasing (`{column}_hist_edges` of the Distribution output) |
| `counts` | Count per bin, one fewer than the edges, 0 or more with a positive total (`{column}_hist_counts`) |

With `custom`, the bins come from the reference, so `histogram`,
`distribution_params`, `mean_std_estimation`, `expected_counts_method` and
`ks` are rejected. `reference` is required with `custom` and not allowed
otherwise. `kolmogorov-smirnov` needs the values of the reference, which a
histogram does not hold: it is left out of the default `metrics` with
`custom`, and rejected at startup if written. The docs of
[Representativeness](../metrics/representativeness.md#getting-the-values)
give a script that prints the values to copy.

> See [Representativeness](../metrics/representativeness.md) for GRTE formula, calibration, and use cases.

> **💡 Runnable example:** See [../../examples/scenario/representativeness.md](../../examples/scenario/representativeness.md) for this metric in a complete pipeline.

#### Diversity

Measures category distribution spread across categorical columns.

```yaml
metrics:
  processors:
    - name: diversity_check
      type: diversity
      columns:
        input: ["class_label", "category"]
      metrics: [simpson, gini, shannon, richness]
```

> See [Diversity](../metrics/diversity.md) for metric interpretation and use cases.

> **💡 Runnable example:** See [../../examples/scenario/diversity.md](../../examples/scenario/diversity.md) for this metric in a complete pipeline.

#### Distribution

Computes one histogram per (selection, column) on ranges you declare. The
histograms are written to `metrics.outputs` like any other metric: per column, `{column}_count` and the
`{column}_hist_*` columns (see [Distribution](../metrics/distribution.md)).
`metrics.outputs.path` is therefore required.

```yaml
metrics:
  outputs:
    path: metrics.parquet                 # required: the histograms are written here
  processors:
    - name: reference_hist
      type: distribution
      columns:
        input: ["age", "income"]
      histogram:
        bins: 20                          # default equal-width bins of the columns given with min and max
        ranges:                           # one entry per input column, no more, no less
          - column: age                   # bins given as edges: 4 age groups
            edges: [0, 12, 18, 60, 100]
          - column: income                # bins given as a range: 20 equal-width bins
            min: 0
            max: 200000
          # - {column: width, min: 0, max: 4096, bins: 64}   # a range with its own number of bins
```

Parameters:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `histogram.bins` | — | Default number of equal-width bins of the columns given with `min` and `max`; required when one of them has no `bins` of its own, refused when no column reads it (every column gives `edges` or its own `bins`) |
| `histogram.ranges` | — (required) | One entry per input column: `column` names the input column described, then either `min` and `max` (the range is cut into equal-width bins, `min < max`: the entry's own `bins` if given, an integer > 0, else `histogram.bins`; not with `edges`) or `edges` (the bin edges, written in the configuration: at least 2 values, finite and strictly increasing). Its columns must equal `columns.input` |

Values outside the declared bins are counted in the first or last bin and
reported as underflow/overflow, with a warning.

> See [Distribution](../metrics/distribution.md) for the histogram columns.
