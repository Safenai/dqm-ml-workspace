# Representativeness Metric

The Representativeness **Metric** checks whether individual feature columns in your dataset match a specified reference distribution: a theoretical one (Normal or Uniform), or a **reference histogram** copied from the output of the [Distribution](distribution.md) processor (see [Comparing against a reference histogram](#comparing-against-a-reference-histogram-custom)). It is used to validate feature health, preprocessing correctness, and synthetic data quality — feature by feature.

Unlike **Domain Gap** (which compares two datasets globally), Representativeness works on a single **Sample Selection** and tells you whether each column "looks right" for its expected distribution.

> **See also:** [Concepts](../formal_concepts.md) for definitions of **Metric**, **Domain Gap**, **Sample Selection**, and related terminology.

## What It Measures

Representativeness answers: *"Does this feature column follow the distribution I expect?"*

### Available Statistical Tests

| Test | What It Computes | Interpretation |
|------|-----------------|----------------|
| **Chi-Square (χ²)** | Goodness-of-fit between observed binned frequencies and expected frequencies; with `custom`, homogeneity of the observed and reference histograms | p-value < alpha → feature **does not** follow the distribution |
| **Kolmogorov-Smirnov (KS)** | Maximum distance between empirical and theoretical CDFs | p-value < alpha → feature **does not** follow the distribution (uses random sampling); `normal` / `uniform` only |
| **Shannon Entropy** | Information diversity of the binned distribution | Higher values → more spread across bins; lower → concentrated in few bins |
| **GRTE** | Granular Relative Theoretical Entropy — exponential gap between observed and theoretical entropy | Higher values → more representative; lower → poorly representative |

### Use Cases

**1. Sanity-check preprocessing**

After scaling, you expect each feature to match a known distribution:

| Transformation | Expected distribution | Representativeness config |
|---------------|----------------------|--------------------------|
| Standard scaling (z-score) | Normal(0,1) | `distribution: normal` |
| Min-max scaling | Uniform(0,1) | `distribution: uniform` |
| Quantile transformation | Uniform(0,1) | `distribution: uniform` |
| Box-Cox / Yeo-Johnson | Approximately normal | `distribution: normal` |

If a feature fails the test after preprocessing, it signals a problem — constant column, extreme outlier, or incorrect transformation.

**2. Validating synthetic tabular features**

When augmenting with synthetic data (GAN, VAE, oversampling), each generated feature should match the real distribution. Representativeness pinpoints *which specific features* deviate — unlike Domain Gap which gives a single global score.

- If all features pass → synthetic data is distributionally faithful.
- If a few features fail → those features need better modelling or post-processing.
- If many features fail → the synthetic data is unlikely to help training.

**3. Feature selection for model compatibility**

Some models perform better when features follow certain distributions:

| Model family | Prefers | Why |
|-------------|---------|-----|
| Linear / Logistic regression, LDA | Normal | Assumes normally distributed predictors |
| SVM with RBF kernel | Normal or near-normal | Sensitive to feature scale and skew |
| k-NN, distance-based | Uniform (after scaling) | Avoids distance domination by skewed features |
| Tree-based (RF, GBM) | No assumption | Robust to any distribution |

Run Representativeness across your feature set to decide which features to keep or transform for your chosen model.

**4. Checking feature engineering outputs**

After applying custom transformations (log, polynomial features, interactions, binning), verify the output matches expectation:

- Log-transform of a positive feature should produce roughly normal (if original was log-normal).
- Interaction features (product of two normals) follow a more complex distribution — but you can check against a uniform reference after rank-based scaling.

**5. Detecting acquisition artifacts across data sources**

When your dataset is assembled from multiple sources, the same feature may behave differently per source. Compare Representativeness results per-source:

- Source A: feature follows normal → healthy
- Source B: same feature fails the test → likely acquisition artifact (sensor difference, clipping, saturation)

This helps decide whether to re-collect, re-normalize, or drop a source for specific features.

## Processor Information

- **Class**: `RepresentativenessProcessor`
- **Package**: `dqm-ml-core`
- **Type Name**: `representativeness`

## Configuration Parameters

### `columns`

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `input` | list[string] | — | Column name patterns (fnmatch) to analyze |
| `exclude` | list[string] | `None` | Column patterns to exclude |
| `rename` | list[dict] | `None` | Rename output columns (`from` → `to`) |
| `prefix` | string | `None` | Prefix prepended to output column names |
| `suffix` | string | `None` | Suffix appended to output column names |

### Top-level

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `distribution` | string | `"normal"` | Reference distribution: `"normal"`, `"uniform"`, or `"custom"` (reference histograms given under `reference`) |
| `reference` | list[{column, edges, counts}] | `None` | The reference histograms of `"custom"`, one per compared column, copied from the Distribution output (see [below](#comparing-against-a-reference-histogram-custom)). Required with `"custom"`, not allowed otherwise |
| `metrics` | list[string] | all four with `normal` / `uniform`; `chi-square`, `grte`, `shannon-entropy` with `custom` | Which tests to run: `chi-square`, `kolmogorov-smirnov`, `shannon-entropy`, `grte`; any other name is rejected at startup, and so is `kolmogorov-smirnov` with `custom` (see [Which Metrics can use a custom distribution](#which-metrics-can-use-a-custom-distribution)) |
| `alpha` | float | `0.05` | Significance threshold for chi-square and KS p-values |
| `epsilon` | float | `1e-9` | Numerical stability constant (rarely needs tuning) |

### `histogram`

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `bins` | int | `10` | Number of bins for histogram-based tests |

### `shannon`

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `threshold` | float | `2.0` | Entropy above this → "high diversity" |

**Note:** Shannon entropy is computed, in natural log (nats), from the **observed** counts per bin: `H = −Σ pᵢ ln pᵢ`. Data spread evenly over the `b` bins scores at most `ln(b)` (2.30 for the default 10 bins); data in a single bin scores 0. The maximum per number of bins is in [`shannon.threshold`](#shannonthreshold). With the `normal`, `uniform` and `user_provided` targets the bins hold equal expected counts, so the entropy carries the same information as GRTE: see [Shannon entropy and GRTE](#4-shannon-entropy-and-grte).

### `grte`

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `threshold` | float | `0.5` | GRTE above this → "high representativeness" |
| `scaling_factor` | float | `-2.0` | Controls how sharply GRTE penalizes entropy gaps |

### `ks`

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `sample_size` | int | `500` | Max per-batch samples for KS test |
| `min_sample_size` | int | `50` | Min per-batch samples for KS test |
| `sample_divisor` | int | `20` | Batch size ÷ divisor = target samples per batch |

The samples are collected only when `kolmogorov-smirnov` is in `metrics`;
`ks.*` changes no other metric. With `distribution: custom`, which runs no
KS, a `ks` block is rejected at startup.

### `expected_counts_method` (optional, default: `"cdf"`)

Controls how expected bin counts are computed for chi-square, GRTE, and Shannon entropy.

| Method | Behaviour | When to use |
|--------|-----------|-------------|
| `cdf` | Exact expected counts via the CDF of the reference distribution. Deterministic — same result regardless of batch size or RNG seed. | **Default.** Recommended for all use cases. Enables batch-invariance testing. |
| `monte_carlo` | Draws `total_count` random samples from the reference distribution and histograms them. Stochastic — varies with batch size and RNG state. | Only to reproduce results computed with it: its chi-square p-values are not valid (see the warning below). |

> **Warning: `monte_carlo` gives invalid p-values.** Its expected counts are a histogram of as many random draws as there are rows, so they are as noisy as the data, and chi-square reads that noise as a mismatch. Measured on rows that follow the target, at alpha 0.05: chi-square flags about 49 % of the datasets with `monte_carlo`, 4.8 % with `cdf`. GRTE gets the same noise through its expected entropy. Do not use `monte_carlo` to decide whether a column follows its distribution; use `cdf`.

### `distribution_params` (optional)

Per-column list of explicit distribution parameters used when `mean_std_estimation` is set to `"user_provided"`:

```yaml
distribution_params:
  - column: feature_x
    mean: 0.0
    std: 1.0
  - column: feature_y
    min: 0.0
    max: 1.0
```

Each entry supports fields:

| Field | Applicable distribution | Description |
|-------|------------------------|-------------|
| `column` | both | Column name this entry applies to (required). |
| `mean` | normal | Mean of the reference normal distribution. |
| `std` | normal | Standard deviation of the reference normal distribution. |
| `min` | uniform | Lower bound of the reference uniform distribution. |
| `max` | uniform | Upper bound of the reference uniform distribution. |

`distribution_params` is read only with `mean_std_estimation: user_provided`.
Set with another mode, it is ignored and a warning at startup names the mode
used. With `user_provided`, a row on a column the processor does not analyse
stops the job at the first batch.

Omit to auto-estimate from data (default behaviour).

### `mean_std_estimation` (optional, default: `"from_all_data"`)

Controls how distribution parameters (mean/std for normal, min/max for uniform) are estimated for generating expected counts in the chi-square test. Expected counts are then computed using the method specified by [`expected_counts_method`](#expected_counts_method-optional-default-cdf).

It applies to `normal` and `uniform` only. With `custom`, the reference histogram gives the target and nothing is estimated: `mean_std_estimation` is rejected at startup.

| Strategy | Behaviour | When to use |
|----------|-----------|-------------|
| `from_all_data` | Estimate from all the rows of the selection, in one pass. The bins are cut on the first batch; each batch also reports its row count, mean and sum of squared deviations (`normal`) or its row count, min and max (`uniform`), merged exactly at the end; the expected counts and the KS curve use the merged parameters. The result does not depend on the batch size. | **Default.** Any dataset. The first batch should still resemble the rest: it places the bins (sorted rows crowd them in one tail, which costs power, not false alarms). |
| `from_first_batch` | Estimate from the first batch's data and reuse for all batches of the same selection. | Reproducing results computed before `from_all_data` became the default. On a dataset larger than one batch, the first batch's sampling error is read as a mismatch of the whole dataset: on rows of the target (1,000 rows, batches of 100, 10 bins), chi-square flags 54 % of shuffled datasets and all sorted ones at alpha 0.05; at 100,000 rows in the default batches of 10,000, 50 %. |
| `per_batch` | Each batch is compared with the target around its own mean/std (min/max for `uniform`). The bins stay those of the first batch (with outer bins, so no value is lost); each batch adds its observed counts and its expected counts, and chi-square, GRTE and Shannon entropy use the sums. KS compares the samples with the mixture of the per-batch curves, each weighted by its row count. | Checking the *shape* of each batch when its location or spread legitimately changes between batches. A drift of the mean across batches is not detected, by design (the domain gap covers it). |
| `user_provided` | Use the explicit per-column parameters from `distribution_params`. | Known reference distribution (e.g. standard-scaled Normal(0,1)). Eliminates data-dependent estimation entirely. See [`distribution_params`](#distribution_params-optional) for format. |

**The default checks a shape, not a reference.** Every strategy but `user_provided` fits the target to the data being checked, so the check answers "is this column normal (uniform)?", not "does it follow the data I trust?". A shift of the whole column is not detected: on normal rows shifted by 0.1 to 0.5 standard deviation (100 to 10,000 rows), chi-square flagged at most 2.2 % and KS at most 0.2 % of the datasets with the parameters estimated from the data; with the parameters given, chi-square flagged 54 % to 100 % of those of 1,000 rows or more. To compare a dataset with a reference dataset (test rows against training rows, for example), use [`distribution: custom`](#comparing-against-a-reference-histogram-custom) with the reference dataset's histogram, or `user_provided` with the reference dataset's mean and standard deviation (min and max for `uniform`).

## Practical Effect of Parameters

### `distribution`: normal vs uniform vs custom

This is the foundational choice — it changes binning strategy, reference generation, and what "passing" means.

| distribution | Bin edges | When to use |
|-------------|-----------|-------------|
| `"normal"` | Quantile-based (equal-probability bins from normal PPF) | Standard-scaled features, residuals, biological measurements, any naturally Gaussian process |
| `"uniform"` | Linear-spaced across the range of the first batch (or `min`/`max` with `user_provided`), plus an outer bin at each end for the values of later batches outside it (expected count 0) | Min-max scaled features, rank-transformed features, categorical encodings, controlled parameters |
| `"custom"` | Taken from the reference histogram | Real-world features with no textbook shape: compare against a trusted dataset, last quarter's data, or real data for synthetic data |

*Tip:* If you're unsure, run both. If a feature passes both tests, it is well-behaved. If it passes normal but not uniform (or vice versa), the pattern tells you something about the data generation process.

### `histogram.bins`

Controls the granularity of all histogram-based tests.

| bins | Effect |
|------|--------|
| 5–10 (default: 10) | Coarse — reliable with fewer samples, but may miss subtle deviations |
| 15–30 | Good balance for 500–5000 samples |
| 50+ | Fine-grained — requires many samples (>10k) to avoid sparse bins and unreliable chi-square p-values |

*Heuristic:* `bins ≈ sqrt(n_samples) / 2` is a common starting point. For 1000 samples, `bins ≈ 16`. For 10000 samples, `bins ≈ 50`.

**⚠️ Warning for large datasets.** At very large n (> 50k), the heuristic gives >100 bins, which produces many sparse bins. Cap bins at 50–100 for n > 100k. At large n, chi-square detects deviations too small to matter whatever the number of bins (see [`alpha`](#alpha)).

**Effect on specific metrics:**

| Metric | Effect of more bins |
|--------|---------------------|
| Chi-square | More degrees of freedom → requires more samples per bin for reliable p-values |
| Shannon entropy | Maximum possible entropy increases: ln(bins) (see [`shannon.threshold`](#shannonthreshold)) |
| GRTE | More bins → finer entropy comparison → potentially larger gaps |

*Tip:* Double bins and re-run. If pass/fail decisions change, you needed more resolution. If they stay the same, bin count is adequate.

### `alpha`

The significance threshold for chi-square and KS p-values. Standard statistical convention, but with two practical twists for dataset building:

**1. Multiple-testing correction.** Testing many features increases false positives — with 100 features at alpha=0.05, expect ~5 false failures by chance.

**2. Sample size.** On data that follows the target, the share of false alarms stays near alpha at every sample size. Measured on N(0, 1) rows, normal target, 10 bins, alpha 0.05, 200 draws:

| Sample size | Parameters given (`user_provided`) | Default (`from_all_data`), one batch | Default, batches of 10,000 |
|---|---|---|---|
| 10,000 | 0.060 | 0.030 | 0.030 |
| 100,000 | 0.055 | 0.015 | 0.010 |

(Estimated parameters give fewer false alarms than alpha: chi-square with parameters fitted on the data is conservative.)

What large n changes is power: the test detects real deviations too small to matter. With the parameters given, a mean shift of 0.02 standard deviations is flagged in 99.9 % of draws at n = 100,000. A p-value below alpha then says the deviation is real, not that it is large. Judge its size too: the chi-square statistic divided by n, or GRTE, which do not grow with n. Lowering alpha with n makes the test blind to deviations that do matter.

### GRTE: `threshold` and `scaling_factor`

GRTE is a custom metric unique to this framework. It converts the gap between observed entropy and expected entropy into a 0–1-ish score:

```
GRTE = exp(scaling_factor × |h_obs - h_exp|)
```

**`scaling_factor`** (default: `-2.0`):

| scaling_factor | Behavior |
|----------------|----------|
| `-1.0` | Gentle penalty — moderate entropy gaps still score ~0.37 |
| `-2.0` (default) | Moderate — entropy gap of 1.0 → GRTE ≈ 0.14 |
| `-4.0` | Aggressive — even small gaps produce near-zero scores |

A negative value means larger entropy gaps produce smaller GRTE scores (approaching 0). The more negative, the more aggressively small gaps are penalized.

*Tip:* If you find all features score very high or very low with little discrimination, adjust `scaling_factor`. Make it more negative (-4.0) to spread scores apart, or less negative (-1.0) to compress them.

**`threshold`** (default: `0.5`):

| threshold | Classifies as "high_representativeness" when |
|-----------|----------------------------------------------|
| 0.3 | Lenient — most features pass |
| 0.5 (default) | Balanced |
| 0.7 | Strict — only very close matches pass |

*Tip:* Calibrate on a known-good feature (one you trust) and a known-bad feature (e.g. a constant column). Set `threshold` between their GRTE scores.

### `shannon.threshold`

The entropy is in natural log (nats), whatever the column. Its maximum, for
data spread evenly over `b` bins, is `ln(b)` (Cover & Thomas 2006,
Theorem 2.6.4: H(X) ≤ log |𝒳|, with equality only for a uniform
distribution); data in a single bin scores 0. With `distribution: uniform`,
values of later batches outside the first batch's range fall in two outer
bins, so the entropy can reach `ln(b + 2)`. The threshold is compared with
this value as is, so its meaning depends on the number of bins:

| bins | Maximum entropy | Maximum with `uniform` and outer bins |
|------|-----------------|---------------------------------------|
| 5 | 1.61 | 1.95 |
| 10 | 2.30 | 2.48 |
| 20 | 3.00 | 3.09 |
| 50 | 3.91 | 3.95 |
| 100 | 4.61 | 4.62 |

A threshold above the maximum is never reached: every column is then
"low diversity".

**References:**

- Shannon, C. E. (1948). A Mathematical Theory of Communication. *Bell
  System Technical Journal* 27, 379–423 and 623–656.
- Miller, G. A. (1955). Note on the bias of information estimates. In
  *Information Theory in Psychology: Problems and Methods*, 95–100. The
  entropy of observed counts is biased low by about (bins − 1) / 2N nats.
- Paninski, L. (2003). Estimation of entropy and mutual information.
  *Neural Computation* 15(6), 1191–1253.
- Cover, T. M. & Thomas, J. A. (2006). *Elements of Information Theory*,
  2nd ed., Wiley, Theorem 2.6.4.

### KS sampling parameters

The KS test uses random sampling per batch to stay efficient on large datasets. Three parameters control the tradeoff:

| Parameter | Default | Effect |
|-----------|---------|--------|
| `sample_size` | 500 | Upper bound — larger = more accurate KS, slower |
| `min_sample_size` | 50 | Lower bound for small batches |
| `sample_divisor` | 20 | Per-batch target = max(50, batch_size ÷ 20), capped at 500 |

For a batch of 100,000 rows: `max(50, 100000÷20=5000)` capped at 500 → 500 samples per batch.

Only needs tuning if KS p-values are unstable across runs — increase `sample_size` to 2000–5000 for more stable estimates.

**⚠️ Stochasticity warning.** At the default 500 samples, the KS D-statistic has a standard error of ~1.36/√500 ≈ 0.06. Small distributional shifts (e.g., 5% contamination) produce D-changes < 0.02, which are swamped by sampling noise. The KS test may not reliably distinguish subtle DQ issues at default settings. Consider increasing `sample_size` to 5000–10000 when stable results are critical.

## Interpretation Rules of Thumb

### Chi-square and KS

| p-value vs alpha | Interpretation | Action |
|------------------|---------------|--------|
| p ≥ alpha | Follows the distribution | Feature is healthy for its expected distribution |
| p < alpha | Does not follow the distribution | Investigate — preprocessing issue, artifact, or genuinely non-conforming feature |

### Shannon Entropy

| Entropy vs threshold | Interpretation |
|---------------------|----------------|
| > threshold | High diversity — feature values are well spread across bins |
| ≤ threshold | Low diversity — feature values concentrate in few bins (potentially constant or skewed) |

### GRTE

| GRTE vs threshold | Interpretation |
|-------------------|---------------|
| > threshold | High representativeness — observed distribution closely matches expected |
| ≤ threshold | Low representativeness — observed distribution deviates meaningfully from expected |

> **Important:** Thresholds (alpha=0.05, shannon=2.0, grte=0.5, bins=10) are defaults that work for many cases but should be calibrated on your specific data. Always confirm with a known-good feature from your own pipeline.

## Caveats and Practical Limitations

### 1. Statistical and practical significance at large sample sizes

As noted in the [`alpha` section](#alpha), chi-square power grows with sample size
while the false-alarm rate on data that follows the target stays near alpha. At large n,
*statistical significance* diverges from *practical significance*: a deviation too small
to matter is flagged as reliably as a large one.

**Recommendations:**

- Read the size of the deviation next to the p-value: the chi-square statistic divided
  by n, or GRTE.
- Track the chi-square statistic as a trend metric: a sudden jump between runs is more
  meaningful than the p-value of a single run.
- When possible, include a known-good control feature to calibrate what "passing" looks
  like at your dataset's sample size.

### 2. KS test stochasticity at default settings

The KS test uses random subsampling (default: 500 samples per batch). At this sample size:

```
SE(D) ≈ 1.36 / √500 ≈ 0.06
```

From controlled testing, two mild contamination levels (5% vs 10% corrupted data) produce
D-statistics within ~0.002 of each other — well inside the noise floor. The KS test cannot
differentiate them at default settings.

**Recommendations:**

- Increase `ks.sample_size` to 5000–10000 for stable estimates when KS results inform
  critical decisions.
- Use chi-square for primary DQ screening — it is deterministic and uses all data.
- Compare KS D-statistics as trends over time rather than as absolute pass/fail signals.

### 3. Sensitivity mismatch: GRTE vs chi-square / KS

GRTE measures entropy gaps, not exact distribution fit. It is intentionally less sensitive
to small deviations:

| Contamination level | Chi-square | KS | GRTE (threshold 0.5) |
|---|---|---|---|
| Clean N(0,1) | ✅ pass | ✅ pass | ✅ 1.00 — high_representativeness |
| 5% corrupted | ❌ p ≈ 0 | ❌ p < 0.05 (if enough KS samples) | ✅ 0.98 — still high_representativeness |
| 20% corrupted | ❌ p ≈ 0 | ❌ p < 1e-9 | ✅ 0.79 — still high_representativeness |
| 50% corrupted | ❌ p ≈ 0 | ❌ p < 1e-80 | ❌ 0.32 — low_representativeness |

GRTE only flags distributions that are ~30%+ contaminated as `"low_representativeness"`
at the default scaling factor (-2.0). A feature can fail chi-square and KS while GRTE
still reports `"high_representativeness"` — this is **not a contradiction**, it reflects
that GRTE captures a different property (entropy similarity, not exact distribution match).

**Recommendations:**

- Do not expect GRTE and chi-square/KS to agree on marginal DQ issues.
- Calibrate the GRTE threshold on known-good and known-bad features (see
  [`threshold and scaling_factor`](#grte-threshold-and-scaling_factor)).
- Use GRTE for tracking *large* distributional shifts over time (drift monitoring),
  not for precise goodness-of-fit checks.
- Lower `scaling_factor` (e.g., -4.0) to make GRTE more sensitive, or raise it (e.g.,
  -1.0) to compress scores toward 1.0.

### 4. Shannon entropy and GRTE

`shannon-entropy` is the entropy `H_obs` of the observed counts; GRTE compares it with
the entropy `H_exp` of the expected counts:

```
GRTE = exp(scaling_factor × |H_exp − H_obs|)
```

With the `normal`, `uniform` and `user_provided` targets, every bin holds the same
expected count, so `H_exp = ln(bins)` and `H_obs ≤ H_exp`. GRTE is then a decreasing
function of the gap `ln(bins) − H_obs`: the two metrics rank columns the same way and
their thresholds map onto each other. With the defaults (10 bins, `scaling_factor` −2),
`shannon.threshold: 2.0` matches a GRTE of `exp(−2 × (2.30 − 2.0)) ≈ 0.55`.

With `distribution: custom`, the expected counts follow the reference histogram and
`H_exp` is the reference's entropy: GRTE then measures the difference from the reference,
and `shannon-entropy` the spread of the data alone.

Neither metric sees *which* bin holds which share: swapping the counts of two bins
keeps both values. Chi-square and KS detect it.

**Recommendations:**

- Keep one of the two for a quick spread check; use chi-square or KS for the fit.
- Adjust `shannon.threshold` when you change `bins` (see
  [`shannon.threshold`](#shannonthreshold)).

### 5. Chi-square blind spot: within-bin distribution changes

Chi-square only counts values per bin — it cannot detect changes within a bin.
This creates a blind spot for certain DQ issues:

| DQ issue | Chi-square (10 bins) | KS test |
|---|---|---|
| Clipping at ±1.5 (PPF bins from N(0,1)) | ❌ Blind — bin counts unchanged, clipped values stay in outermost bins | ✅ Detects via CDF jump at clip boundaries |
| Outliers at ±10 | ✅ Detects — mass shifts to outermost bins | ✅ Detects |
| Mode collapse (bimodal generator) | ✅ Detects — central bins lose mass | ✅ Detects |
| Sensor saturation at boundary | ❌ Blind if boundary is inside outermost bin edge | ✅ Detects |

**Recommendation:** with `normal` / `uniform`, always run KS alongside chi-square. Their blind spots are
complementary. The configuration example in the next section shows a recommended
setup with both enabled and tuned parameters.

## Comparing against a reference histogram (`custom`)

Many real features follow no textbook distribution (ages, incomes, sensor
readings). With `distribution: custom`, representativeness compares each
column against a **reference histogram** computed from data you trust:

1. Run the [Distribution](distribution.md) processor on the trusted data. Its
   metrics file holds, per column, the bin edges and counts
   (`{column}_hist_edges`, `{column}_hist_counts`).
2. Read the edges and counts of each column (see
   [Getting the values](#getting-the-values)).
3. Copy them under `reference:` in the representativeness configuration:

```yaml
metrics:
  processors:
    - name: train_conformance
      type: representativeness
      columns:
        input: [brightness, contrast]
      distribution: custom
      metrics: [chi-square, grte]
      reference:                       # copied from the Distribution output
        - column: brightness
          edges: [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
          counts: [12, 40, 95, 160, 210, 180, 120, 60, 18, 5]
        - column: contrast
          edges: [0.0, 0.25, 0.5, 0.75, 1.0]
          counts: [30, 410, 380, 80]
```

Every selection of the run is compared against the same reference. No file
is read: the reference is part of the configuration.

**Checked at startup**, before any data is read, with an error naming the
processor and the column:

- `custom` without `reference`, or `reference` with `normal` / `uniform`;
- `edges` must have one value more than `counts`, and be finite and strictly
  increasing;
- `counts` must be 0 or more, with a positive total;
- a column listed twice in `reference`;
- every compared column needs a `reference` entry, and every entry must be a
  compared column. With patterns or `exclude` in `columns`, this is checked on
  the first batch, once the columns are resolved;
- `histogram`, `distribution_params`, `mean_std_estimation`,
  `expected_counts_method` and `ks`, which have no meaning against a
  reference histogram (see [How the comparison works](#how-the-comparison-works)).

The reference range should cover the data: values outside it are counted in
the first and last bins.

### Getting the values

The Distribution output is a metrics Parquet file with one row per
selection and list columns, which cannot be copied by hand. This script
prints the edges and counts of one column, as two plain lines:

```python
import sys
import pyarrow.parquet as pq

path, selection, column = sys.argv[1:4]
row = next(r for r in pq.read_table(path).to_pylist() if r["selection"] == selection)
print(f"edges: {[float(f'{e:.12g}') for e in row[column + '_hist_edges']]}")
print(f"counts: {row[column + '_hist_counts']}")
below, above = row[column + "_hist_underflow"], row[column + "_hist_overflow"]
if below or above:
    print(f"# {below} values below and {above} above the range, counted in the first and last bins")
```

Save it as `get_reference.py` and run:

```bash
python get_reference.py <metrics file> <selection> <column>
```

Output for `contrast` (20 bins) in the metrics file of the
`distribution_reference` example, selection `train`:

```
edges: [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0]
counts: [40399, 100567, 134461, 149695, 149779, 140172, 124608, 105121, 85716, 66462, 49510, 34648, 23038, 13784, 7867, 3635, 1492, 434, 50, 3]
```

Edges are rounded to 12 significant digits: the equal-width edges carry
float noise such as `0.15000000000000002`. When values of the trusted data
fell outside the range, a third line says how many:

```
# 12 values below and 3 above the range, counted in the first and last bins
```

They are already counted in the first and last bins; widen the range of the
Distribution processor if there are many.

### Which Metrics can use a custom distribution

- **Chi-square, GRTE and Shannon entropy** need only the histogram: they run
  against a custom distribution, and are its default `metrics`.
- **KS** compares the values themselves, so it needs the values of the
  reference, which a custom distribution does not hold. Writing
  `kolmogorov-smirnov` with `custom` stops the job at startup.
- Against `normal` / `uniform`, KS still runs (one-sample, on a random subset
  of the observed values).

### How the comparison works

- **Bins come from the reference.** The observed histogram is counted on the
  reference's bin edges; nothing is re-binned. `histogram`,
  `distribution_params`, `mean_std_estimation`, `expected_counts_method` and
  `ks` have no meaning here and are rejected.
- **Chi-square is a two-sample test.** The reference is a sample too: its
  counts are not taken as exact. Chi-square tests whether the observed and the
  reference counts come from the same distribution (the homogeneity test of
  the 2 × k table of both histograms, on the bins where either count is
  positive, with k − 1 degrees of freedom). Fewer than 2 such bins give
  `insufficient_bins`. Copy the reference counts as they are, not rescaled or
  turned into proportions: the test reads their total as the reference's
  sample size.
- **GRTE** uses the reference counts rescaled to the observed total as
  expected counts, `expected = counts_ref × total_observed / total_ref`, with
  the same formula as for `normal` / `uniform`. **Shannon entropy** is the
  entropy of the observed counts on the reference's bins.
- **Values outside the reference range** are counted in the first or last bin,
  a warning is logged, and the counts are reported as `underflow` / `overflow`
  in `_metadata`.
- **Values in bins where the reference has no value** count in chi-square as
  a difference from the reference; a warning is logged and the count is
  reported as `observed_in_empty_reference_bins` in `_metadata`.

### Honest reading of the results

- The reference is an **estimate** too, which the two-sample test accounts
  for: the false-alarm rate stays at alpha whatever the sizes of the reference
  and of the compared data. A test taking the reference counts as exact would
  not: on 1,000 compared rows drawn from the reference's distribution, at
  alpha 0.05, it flags

  | Compared rows / reference rows | Reference taken as exact | Two-sample test |
  |---|---|---|
  | 0.01 | 5.7 % | 5.3 % |
  | 0.1 | 8.1 % | 4.6 % |
  | 0.25 (an 80 / 20 split) | 14.6 % | 4.6 % |
  | 0.5 | 29.1 % | 5.3 % |
  | 1 | 53.3 % | 5.6 % |

  A small reference still costs power: it makes real differences harder to
  detect.
- Many `underflow` / `overflow` values mean the data left the reference
  range: check the data, or recompute the reference on a wider range.
- A reference describes the data at the time it was computed. Recompute it
  when the expected data legitimately changes.

> **Representativeness or Domain Gap?** Conformance of a selection to a
> theoretical distribution or a reference histogram is representativeness.
> The shift **between two selections of the same run** is measured by
> [Domain Gap](domain_gap.md).

## YAML Configuration Examples

### Minimal — check all numeric columns against normal distribution

```yaml
metrics:
  processors:
    - name: repr_check
      type: representativeness
      columns:
        input: ["*"]
```

### Full — all parameters customized

```yaml
metrics:
  processors:
    - name: repr_check
      type: representativeness
      columns:
        input: ["feat_*", "score_*"]
        exclude: ["feat_id"]
      distribution: normal
      metrics: ["chi-square", "kolmogorov-smirnov", "shannon-entropy", "grte"]
      alpha: 0.01
      histogram:
        bins: 20
      shannon:
        threshold: 3.0
      grte:
        threshold: 0.6
        scaling_factor: -2.5
      ks:
        sample_size: 2000
        min_sample_size: 100
        sample_divisor: 10
```

### Validating synthetic data

```yaml
metrics:
  processors:
    - name: synthetic_check
      type: representativeness
      columns:
        input: ["*"]
      distribution: normal
      metrics: ["chi-square", "grte"]
      histogram:
        bins: 20
      grte:
        threshold: 0.5
```

### Checking min-max scaling (uniform expected)

```yaml
metrics:
  processors:
    - name: scaling_check
      type: representativeness
      columns:
        input: ["*"]
      distribution: uniform
      metrics: ["chi-square", "kolmogorov-smirnov"]
      alpha: 0.01
```

## Output

For each input column `X` and each enabled metric, the processor produces:

| Output column | Type | Description |
|---------------|------|-------------|
| `X_chi-square_p_value` | float | Chi-square p-value |
| `X_chi-square_statistic` | float | Chi-square test statistic |
| `X_chi-square_interpretation` | string | "follows_distribution" or "does_not_follow_distribution" |
| `X_kolmogorov-smirnov_p_value` | float | KS p-value |
| `X_kolmogorov-smirnov_statistic` | float | KS test statistic |
| `X_kolmogorov-smirnov_interpretation` | string | "follows_distribution" or "does_not_follow_distribution" |
| `X_shannon-entropy_entropy` | float | Shannon entropy (natural log) |
| `X_shannon-entropy_interpretation` | string | "high_diversity" or "low_diversity" |
| `X_grte_grte_value` | float | GRTE score |
| `X_grte_interpretation` | string | "high_representativeness" or "low_representativeness" |

With `distribution: custom`, `_metadata` contains `"distribution": "custom"`,
`reference` (`source: "configuration"` and the reference's `sample_count` per
column) and, per column, `bins`, `reference_sample_count`, `underflow`,
`overflow` and `observed_in_empty_reference_bins` (values in bins where the
reference has no value, counted in chi-square).
