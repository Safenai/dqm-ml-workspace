# PCA

The `pca` encoder projects the rows of its input on principal components
given inline in the configuration, typically copied from a scikit-learn
`PCA` fitted elsewhere. It emits a shorter vector that a
[Domain Gap](domain_gap.md) processor can consume, with the same basis for
every selection. dqm-ml fits nothing.

## Read this first: what a projection cannot see

A gap measured after PCA only sees differences **inside the kept
components**. The components are usually chosen on reference data, by how
much of its variance they hold. A shift along a direction where the
reference barely varies is dropped by the projection, and the gap stays
flat however large that shift is.

Keeping 95% of the reference's variance reconstructs the reference well. That
says nothing about how well it detects a shift in new data.

Guidance: **for a gap, keep all components when the width allows it.** With
as many components as input values, no `scale` and no whitening, the
projection is a rotation: distance-based gaps (`mmd_linear`, for example)
are unchanged. Reduce the dimension mainly to cut the cost of the gap.

## Processor Information

- **Class**: `PcaEncoderProcessor`
- **Package**: `dqm-ml-encoders` (install with `pip install "dqm-ml[encoders]"`)
- **Type Name**: `pca`

## Configuration

```yaml
features:
  processors:
    - name: project_quality                     # also the output column
      type: pca
      columns:
        input: [brightness, contrast, sharpness]   # several scalar columns, in this order
      encoder:                                    # computed elsewhere (e.g. scikit-learn)
        mean: [0.50, 0.29, 0.50]                  # required: subtract first, one value per input column
        scale: [0.22, 0.16, 0.31]                 # optional: divide after centring
        components:                               # one row per component, one value per input column
          - [0.71, 0.70, 0.05]
          - [-0.10, 0.08, 0.99]
        whiten: false                             # default, as scikit-learn; true: each component divided by its spread
        # explained_variance: [1.83, 0.92]        # required with whiten: true; one value per component
gap:
  processors:
    - name: gap
      type: domain_gap
      columns: {input: [project_quality]}
      distance: {metric: mmd_linear}
```

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `columns.input` | list[string] | — (required) | Several scalar numeric columns, stacked in the order given, or vector columns, concatenated in the order given (the channels of time Series Samples, for example, see [Series](#series)); by name (no wildcard) |
| `encoder.mean` | list[float] | — (required) | Subtracted first; one value per input value |
| `encoder.scale` | list[float] | — (no scaling) | Divides each centred value; one value > 0 per input value |
| `encoder.components` | list[list[float]] | — (required) | One row per output value; each row has one value per input value |
| `encoder.whiten` | bool | `false` | Divide each output value by the square root of its `explained_variance` |
| `encoder.explained_variance` | list[float] | — | One value > 0 per row of `components`; required with `whiten: true`, rejected without it |

The number of components is the number of rows of `components`.

## Output

| Column | Type | Description |
|--------|------|-------------|
| `<name>` (the processor name) | fixed-size list of float32, width k (rows of `components`) | `((x − mean) / scale) · componentsᵀ`, computed in float64; with `whiten`, each value divided by `√explained_variance` of its component |

To get another column name, rename the processor. The projection uses the
same basis for every row, batch and selection, so the output does not depend
on how the data is split.

## Input

- **Several scalar columns:** each row is the vector of their values, in the
  order of `columns.input`. The order must match the order of the columns
  the parameters were computed on; dqm-ml cannot check it.
- **Vector columns** (lists of numbers, for example an embedding, or the
  channels of time Series Samples): the values of the first column, then
  of the next, in the order of `columns.input`; the width is the sum of
  their list sizes. A list column that is not fixed-size must hold lists of
  one length on every row. Vector and scalar columns cannot be mixed.

## Nulls

A null, NaN or infinite value in an input column stops the job at the batch
that holds it. The message names the column, the first row and the number of
rows affected, and says to fill or filter the data before dqm-ml. There is no
imputation, as with scikit-learn's `PCA.transform`.

## Checks

| Checked | When |
|---------|------|
| `mean`, `scale` and every row of `components` have the same length; `scale` > 0; every value finite | Startup |
| `whiten: true` has `explained_variance`, one value > 0 per component; `explained_variance` without `whiten: true` is rejected | Startup |
| At least one `mean` value per input column | Startup |
| The input names columns (no wildcard), and they exist | Startup, then the first batch |
| The input's width (scalar columns, or the list sizes together) equals the length of `mean` | First batch |
| The lists of a column have one length on every row (whole Series of one length) | Every batch |
| No null, NaN or infinite value in the input | Every batch |
| **Not checked**: that the columns are in the same order, units and normalization as when the parameters were computed | — |

## Series

On a loader with a `series` block (see
[Time Series](../configuration/data_selection.md#36-time-series)), each row
is a Sample and each channel a list of its values. Name the channels in
`columns.input`: each Sample is flattened into one vector of steps ×
channels, **channel-major**: all the steps of the first channel of
`columns.input`, then all the steps of the next. The PCA must be fitted
outside DQM-ML on vectors built in the same order, for example with numpy:

```python
# windows: shape (Samples, steps, channels), channels in the order of columns.input
X = windows.transpose(0, 2, 1).reshape(len(windows), -1)   # channel-major
pca = PCA(n_components=4).fit(X)
```

A channel written by [Angle](angle.md) (`<channel>_sin`, `<channel>_cos`)
is read the same way.

**One width.** The projection needs one width, the length of `mean`:

- `sample: window`: every Window has `read_window` steps, so the width is
  `read_window` × channels.
- `sample: series`: whole Series must all have the same length. Series of
  different lengths (between two events, for example) are time-normalised
  by the user **before DQM-ML**: each resampled to the same N points over
  its duration, a common practice before a PCA. The duration is then lost
  from the shape: keep it as a column of the Series (one value per Series),
  which the metrics read as any column. Choose `read_window` from the
  lengths: N or more reads whole Series.

Whole Series of different lengths in one batch stop the job, naming two
Series and their lengths; a batch whose width differs from `mean` stops it
too. Time-normalise the Series before DQM-ML, or read them with
`sample: window`.

**Standardization per Sample.** PCA on raw values is dominated by the
level and the scale of each channel, which Features such as the mean and
the standard deviation already show. To compare shapes, the user
standardizes each channel of each Sample (minus its mean, divided by its
standard deviation) before DQM-ML, with the time normalisation, and fits
the PCA on the standardized Samples. This is not the dataset `mean` and
`scale` of the encoder, which apply to every Sample alike.

[`examples/config/series_pca_gap.yaml`](../../examples/config/series_pca_gap.yaml)
reads climbs resampled to 8 points and standardized, with their duration,
projects them, and measures the gap between two splits.

## From scikit-learn

```python
scaler = StandardScaler().fit(X)                  # optional
pca = PCA(n_components=2, whiten=False).fit(scaler.transform(X))
mean = scaler.mean_ + scaler.scale_ * pca.mean_   # pca.mean_ alone without a scaler
scale = scaler.scale_                             # omit without a scaler
components = pca.components_
whiten = pca.whiten                               # with True, also:
explained_variance = pca.explained_variance_
```

With a scaler, scikit-learn's PCA subtracts its own `pca.mean_` after
scaling. When the PCA is fitted on the same data as the scaler, that mean is
close to zero; when it is fitted on other data, it is not, and ignoring it
shifts every output. The formula for `mean` above folds it in exactly:
`(x − scaler.mean_) / scaler.scale_ − pca.mean_` equals
`(x − mean) / scale`. The result equals `pca.transform(scaler.transform(X))`,
with or without whitening.

## Related

- [Domain Gap](domain_gap.md) — measuring the gap on the projection
- [Width and cost of the gap metrics](domain_gap.md#width-and-cost) — how the output width drives the time and memory of each gap
- [Features configuration: pca](../configuration/features.md#pca)
