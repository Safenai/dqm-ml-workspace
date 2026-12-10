# PCA Encoder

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
| `columns.input` | list[string] | — (required) | Several scalar numeric columns, stacked in the order given, or one fixed-size vector column; by name (no wildcard) |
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
- **One vector column** (fixed-size list, for example an embedding): its
  width is the number of input values. A vector column must be the only
  input.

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
| With several input columns: one `mean` value per column | Startup |
| The input names columns (no wildcard), and they exist | Startup, then the first batch |
| A vector input's width equals the length of `mean` | First batch |
| No null, NaN or infinite value in the input | Every batch |
| **Not checked**: that the columns are in the same order, units and normalisation as when the parameters were computed | — |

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
- [Features configuration: pca](../configuration/features.md#pca-encoder)
