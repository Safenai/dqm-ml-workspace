# Distribution Processor

The Distribution processor describes the data as **histograms**: one histogram
per column and per **Sample Selection**, counted on bins you declare: a value
range cut into equal-width bins, or explicit bin edges.
The histograms are metrics like any other: the job writes them to
`metrics.outputs`, as `{column}_hist_*` columns.

Typical uses:

- **Monitor drift over time** — save the histogram of each delivery and compare them.
- **Describe a source** — keep the histogram of a trusted source next to its other metrics.
- **Give a reference to Representativeness** — copy the histogram of trusted data under `reference:` of a [Representativeness](representativeness.md) processor with `distribution: custom`, then check new data against it.

## From a histogram to a reference

```mermaid
flowchart LR
    A["Run 1<br/>trusted data"] -->|"distribution processor"| F[("metrics.parquet")]
    F -->|"edges and counts, copied"| C["reference: in the<br/>configuration"]
    C --> R["Run 2: representativeness<br/>distribution: custom"]
```

1. **Run 1.** The `distribution` processor counts each column on its
   declared bins (equal-width bins between `min` and `max`, or explicit
   `edges`), and the job writes the histograms to `metrics.outputs`.
2. **Copy.** Print the edges and counts of each column with the script of
   [Getting the values](representativeness.md#getting-the-values), and paste
   them under `reference:`.
3. **Run 2.** Representativeness with `distribution: custom` compares every
   selection against these histograms. Run 2 reads no file of run 1: the
   reference is part of its configuration.

> **See also:** [Concepts](../formal_concepts.md) for definitions of **Metric**, **Sample Selection**, and related terminology.

## Processor Information

- **Class**: `DistributionProcessor`
- **Package**: `dqm-ml-core`
- **Type Name**: `distribution`

## Configuration

```yaml
metrics:
  outputs:
    path: metrics.parquet           # required: the histograms are written here
  processors:
    - name: reference_hist
      type: distribution
      columns:
        input: ["age", "income"]
      histogram:
        bins: 20
        ranges:
          - column: age
            min: 18
            max: 80
          - column: income
            min: 0
            max: 200000
```

A column can give explicit bin edges instead of a range, for bins that mean
something (age groups, thresholds, operating limits) or for skewed data:

```yaml
      histogram:
        bins: 20                    # read only by the columns with min and max
        ranges:
          - column: age
            edges: [0, 12, 18, 60, 100]   # 4 bins: children, teenagers, adults, seniors
          - column: income
            min: 0
            max: 200000
```

Columns rarely need the same resolution. A column given with `min` and `max`
can set its own number of bins; the others keep `histogram.bins`:

```yaml
      histogram:
        bins: 10                                       # default of the min/max columns
        ranges:
          - {column: brightness, min: 0.0, max: 1.0}   # 10 bins
          - {column: width, min: 0, max: 4096, bins: 64}
          - {column: contrast, edges: [0.0, 0.2, 0.6, 1.0]}
```

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `columns.input` | list[string] | — (required) | Columns to describe. Wildcards are allowed; they are resolved on the first batch of each selection |
| `histogram.bins` | int | — | Default number of equal-width bins of the columns given with `min` and `max`. Required when one of them has no `bins` of its own; refused when no column reads it (every column gives `edges` or its own `bins`) |
| `histogram.ranges` | list | — (required) | One entry per input column: `column` names the input column described, then either `min` and `max` (the range is cut into equal-width bins, `min < max`: the entry's own `bins` if given, an integer > 0, else `histogram.bins`) or `edges` (the bin edges, written in the configuration: at least 2 values, finite and strictly increasing). Its columns must equal `columns.input` |

Validation rules:

- The columns of `histogram.ranges` must be **exactly** the input columns. A
  missing or extra range is a configuration error that lists both sides.
- A column gives either `min` and `max` or `edges`, never both; a column may appear only once.
- `bins` in an entry is only for `min` and `max`: with `edges` it is an error (the edges already fix the bins).
- `histogram.bins` is required when a `min`/`max` column has no `bins` of its own, and refused when no column reads it.
- `min` and `max` must be finite with `min < max`.
- `edges` needs at least 2 values (one bin), all finite and strictly increasing.
- `metrics.outputs.path` must be set, since that is where the histograms go.

### Choosing ranges and edges

Bins are declared rather than learned from the data so that every selection
and every run counts values on the **same** bins. Pick ranges that cover the
values you expect (for example, the valid domain of the column). Give `edges`
when the bins have a meaning of their own, or when equal-width bins would put
most values in a few bins.

A value equal to an inner edge is counted in the bin it opens; the last edge
belongs to the last bin. Values below the first edge (`min`) are counted in
the first bin and values above the last edge (`max`) in the last bin; they are also reported in `{column}_hist_underflow` /
`{column}_hist_overflow` and a warning is logged. Many clipped values usually mean the declared range is too
narrow.

## Output

The histograms are written to `metrics.outputs`, one row per selection. Per
input column:

| Column | Type | Description |
|--------|------|-------------|
| `{column}_count` | int64 | Number of valid numeric values counted (nulls and non-numeric values are ignored), clipped values included |
| `{column}_hist_edges` | list[float64] | Bin edges: the declared `edges`, or `bins + 1` equal-width edges (the column's `bins`, else `histogram.bins`) |
| `{column}_hist_counts` | list[int64] | Count per bin, clipped values included; sums to `{column}_count` |
| `{column}_hist_proportions` | list[float64] | Share of the values in each bin (counts divided by `{column}_count`), summing to 1; null when the column has no valid value |
| `{column}_hist_underflow` | int64 | Values below the first edge (counted in the first bin) |
| `{column}_hist_overflow` | int64 | Values above the last edge (counted in the last bin) |

When the job has several selections (for example with a `split`), each
selection's histograms are in its own row.

### Two histograms of the same column

The metrics output prefixes a metric with its processor name when two
processors write the same name in a selection. Two `distribution` processors
on `age` (say `fine` with 40 bins and `coarse` with 10) therefore give
`fine_age_hist_edges`, `coarse_age_hist_edges`, and so on.

### Reading the histograms yourself

The histogram columns are ordinary list columns. Read only the ones you need:

```python
import pandas as pd

hist = pd.read_parquet(
    "metrics.parquet",
    columns=["selection", "age_hist_edges", "age_hist_counts"],
)
```

**pandas and missing values.** A selection without a metric has a null cell.
pandas turns an integer column holding a null (such as
`age_hist_underflow`) into `float64` with `NaN`. pyarrow
(`pyarrow.parquet.read_table`) keeps the integer type.

## Things to keep in mind

- **Declare ranges and edges deliberately.** Bins never move. If the data goes
  beyond the declared bins, it piles up in the edge bins and is reported as
  underflow/overflow.

## Related

- [Metrics configuration: distribution](../configuration/metrics.md#distribution)
- Example: [`examples/config/distribution_reference.yaml`](../../examples/config/distribution_reference.yaml)
