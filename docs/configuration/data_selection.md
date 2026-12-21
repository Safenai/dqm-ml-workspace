## 3. Data Selection — Where Data Comes From

The `dataloaders` section defines one or more data sources. Each data source produces one or more **Sample Selections** — named subsets that flow into each interface's processors.

### 3.1 Data Loaders

```yaml
dataloaders:
  # Storage of every loader without its own (optional, overrides the root storage)
  storage:
    type: local                    # or s3

  # List of data sources
  loaders:
    - name: my_training_data
      type: parquet                # or csv
      path: "data/train.parquet"
      batch_size: 5000             # rows per batch (default: 10000)
      id_column: id                # row identifier column; false: none, on purpose (warning when absent)
      storage:                     # optional — overrides dataloaders.storage for this loader
        type: local
```

Both loader types read their data file, and the image files listed in it
(see [3.3](#33-decoders)), through the loader's `storage`:
with an `s3` storage, `path` and the image paths are relative to the bucket.
A loader without its own `storage` uses `dataloaders.storage`, else the root
`storage` (see [Storage](global.md#41-storage)); without any of them, they are
local paths.

`id_column` names the column that identifies each row: it is the loader's
data contract. The features output always holds it, so its rows can be
joined back to the input rows. The column must exist (startup error listing
the columns there) and hold no null (error naming the batch).
`id_column: false` declares that the data has no id column, on purpose: the
loader runs without traceability and without warning, and its rows in the
features output carry no id (the id column of another loader is null for
them). A loader that sets neither runs the same way, with a warning:
running without `id_column` is deprecated, and `id_column` (a column or
`false`) will be required on every loader in the next release.

Both loader types read `batch_size` rows at a time, so the whole file is
never held in memory. A CSV file is read once more at startup to fix the
type of every column: a column keeps the same type in every batch (a
column of integers with a missing value reads as floats, a column mixing
numbers and text reads as text, as a whole-file read would).

Supported data types:

| Type | Description |
|------|-------------|
| `parquet` | Apache Parquet files — recommended for large datasets |
| `csv` | Comma-separated values — read in batches, slower than Parquet |

#### Choosing Your Data Format

| Format | Best For | Limitations |
|--------|----------|-------------|
| **Parquet** | Large datasets, columnar data, analytics | Not human-readable |
| **CSV** | Small datasets, interoperability | Slower, larger files |

**Recommendation**:

- **< 1 GB**: CSV is fine
- **> 1 GB**: Use Parquet for speed and memory efficiency
- **Production pipelines**: Parquet with compression

#### Batch Size Guide

| Data Size | Recommended Batch Size | Why |
|-----------|------------------------|-----|
| **< 100 MB** | 10,000 | Default works well |
| **100 MB – 1 GB** | 10,000 – 50,000 | Balance memory/performance |
| **1 – 10 GB** | 50,000 – 100,000 | Larger batches more efficient |
| **> 10 GB** | 100,000+ | Adjust based on available RAM |

> **Tip:** Start with the default (10,000) and increase if you have plenty of RAM. Smaller batches mean more overhead.

### 3.2 Sample Selections

A loader creates selections based on three strategies:

**Single Selection (Full Dataset)** — one selection containing all rows:

```yaml
loaders:
  - name: train_data
    type: parquet
    path: "data/train.parquet"
    id_column: id
```

→ Creates 1 selection: `train_data`

**Filtered Selection** — narrow rows by a metadata qualifier:

```yaml
loaders:
  - name: wildlife
    type: parquet
    path: "data/images.parquet"
    id_column: id
    filters:
      - column: animal           # boolean column — keep only rows where animal=True
        values: [True]
```

→ Creates 1 selection: `wildlife`

> Filters are best for metadata qualifiers like `animal`, `domain` (interior/exterior), or `year`. They narrow the row set before any split is applied.

**Split Selection** — partition rows into named groups for comparison:

```yaml
loaders:
  - name: by_class
    type: parquet
    path: "data/images.parquet"
    id_column: id
    split:
      by: class                   # column to split on
      values: [cat, dog, bird]    # create one selection per value (wildcards supported)
      exclude: [horse]            # exclude specific values (wildcards supported)
```

→ Creates 3 selections: `by_class_cat`, `by_class_dog`, `by_class_bird`

> If `values` is omitted, all unique values in the column are used as individual selections.

**Combine filters + split** — narrow then partition:

```yaml
loaders:
  - name: wildlife
    type: parquet
    path: "data/images.parquet"
    id_column: id
    filters:
      - column: animal
        values: [True]
    split:
      by: class
      values: [cat, dog]
```

→ Creates 2 selections (`wildlife_cat`, `wildlife_dog`), both containing only `animal=True` rows. This pattern is useful for gap analysis between comparable subsets.

**Selection naming**:

| Configuration | Selection Name(s) |
|--------------|------------------|
| No split | `<loader_name>` |
| With split | `<loader_name>_<value>` |

#### Pairs

The gap processors compare selections two by two. By default they compare
every pair of selections. `dataloaders.pairs` chooses the pairs, by
**selection name** (`<loader>`, or `<loader>_<value>` with a `split`):

```yaml
dataloaders:
  loaders:
    - name: animals
      type: parquet
      path: animals.parquet
      id_column: id
      split:
        by: source
        values: [studio, outdoor, zoo]   # animals_studio, animals_outdoor, animals_zoo
    - name: kitti
      type: parquet
      path: kitti.parquet                # kitti
      id_column: id
  pairs:
    include:
      - [animals_studio, animals_outdoor]
      - [animals_*, kitti]
```

- `include` lists the pairs to compare. Omitted, every pair is compared.
  An empty list is rejected.
- `exclude` lists pairs removed from `include` (or from every pair).
- An entry with **two** elements compares every selection matched by the
  first with every selection matched by the second. An entry with
  **one** element compares the selections it matches with each other.
- Each element is a selection name or a pattern with `*`, `?` or
  `[...]`. Quote a pattern holding `?` or `[...]` (`"cam?"`): YAML
  does not read them unquoted in a `[...]` list. A pattern matches every selection name, also a loader name
  without split (`coco_*` matches a loader named `coco_extra`).
- A selection is never compared with itself, the order in a pair does
  not matter, and a pair listed twice is compared once. In the output,
  the selection discovered first is the source.

Wildcard examples:

```yaml
  pairs:
    include:
      - [coco_*]            # every pair among coco_train, coco_val, coco_extra
      - ["cam?", kitti]     # cam1, cam2, cam3 against kitti
      - ["cam[12]"]         # cam1 against cam2
    exclude:
      - [coco_train, coco_extra]
```

The pairs are checked at startup, before any data is read (also in a job
without gap processors):

- a name without wildcard that is not a selection stops the job, and the
  message lists the selection names;
- a pattern that matches no selection logs a warning;
- pairs that leave nothing to compare stop the job.

Selection names must be unique: a loader `coco` split on `train` and a
loader named `coco_train` both give `coco_train`, and the job stops at
startup naming both loaders.

### 3.3 Decoders

`path` is the table. `decoders` lists the columns of that table that hold encoded values (bytes) or file paths, and how to decode them. Images are the only type in this release.

```yaml
loaders:
  - name: source_dataset
    type: parquet
    path: "data/images.parquet"
    id_column: id
    decoders:
      - column: image_path
        type: image
        prefix: /data/images
      - column: thumbnail
        type: image
        mode: L
```

Each value of a decoder column is read this way:

- **bytes** are kept, and decoded by the processors that read the column;
- a **string** is a file path: the loader reads the file through its `storage`, with `prefix` prepended when set (`prefix/<value>`, for relative paths like `images/001.jpg`), and hands the processors its bytes.

| Option | Description |
|--------|-------------|
| `column` | Column holding bytes or file paths. One decoder per column. The column must exist in every data file of the loader. |
| `type` | What the column holds: `image` |
| `prefix` | Prepended to each path before it is read (optional) |
| `mode` | `image` only: `RGB` or `L` (optional) |

**`mode`**:

- Omitted: each processor converts the image as it does by default.
- Given: it applies to every processor reading the column. `RGB` converts to 3 color channels. `L` converts to gray; an image embedding model then gets that gray value on its 3 input channels.
- `L` converts to gray with the BT.709 weights, the same weights `image_features` uses by default (the image library's own gray conversion uses BT.601). An `image_features` processor reading that column cannot set other `luminosity_weights`: the job stops at startup and says to remove `mode: L` or `luminosity_weights`.

A decoder whose column is not in the data stops the job when the loader opens its files, before any row is read. The error names the loader, the column and the file, and lists the columns the file has. For a folder of parquet files, every file is checked. A missing data file still follows `errors.tabular.on_file_not_found`.

A binary column with no decoder is still read as an image by the image processors.

The loader replaces each path by the bytes of its file, so the processors and a features output `include` of that column see the bytes, not the path. Keep a copy of the path in another column to write it out.

### 3.4 Transform

The `transform` parameter casts a column from its original type to another type. This is useful for enabling metrics on text columns or reducing memory usage.

```yaml
loaders:
  - name: data
    type: parquet
    path: "data/dataset.parquet"
    id_column: id
    transform:
      - column: age
        to_type: float32          # cast int → float32
        in_place: false           # keep age, add age_float32
      - column: score
        to_type: float32          # cast float64 → float32 (memory saving)
        in_place: true            # overwrite score in-place
      - column: label
        to_type: categorical      # cast str → categorical
        in_place: true
      - column: is_valid
        to_type: int32            # cast bool → 0/1
        in_place: false
```

When `in_place` is `false` (default), the original column is kept and a new column is added with the name `<original_column>_<to_type>`. When `in_place` is `true`, the original column is overwritten.

Supported type conversions:

| To `int32` | `int64` | `float32` | `float64` | `bool` | `str` | `categorical` |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| int64 | int32 | int32/int64 | int32/int64/float32 | int32/int64 | any | str |
| float32 | float64 | float64 | — | — | — | — |
| bool | bool | bool | bool | — | — | — |

Common use cases:

- `float64 → float32`: Reduce memory usage by 50%; most ML models consume float32
- `int → float64`: Enable normalization and scaling before metrics computation
- `bool → int32`: Convert booleans to 0/1 for numeric metrics
- `str → categorical`: Enable completeness/representativeness/diversity metrics on text columns

### 3.5 Error Handling

The loaders follow the root [`errors`](global.md#43-errors-global) block
when a file cannot be read:

- a missing data file or image file follows `errors.tabular.on_file_not_found`
  (`fail_fast` by default): the job stops with the loader name and the path;
  with `silent_fail`, a missing data file skips the loader with a warning
  and a missing image file gives a null image;
- any other image read error (storage error, permission) follows
  `errors.images.on_decode_failure`.

```yaml
errors:
  tabular:
    on_file_not_found: silent_fail   # tolerate missing image files
```

### 3.6 Time Series

A loader with a `series` block reads its rows as the steps of time Series:
one row per step, a column naming the Series, a column giving the time of
the step, and numeric columns holding the values (the **channels**). The
job groups the rows into Series and builds the **Samples** the processors
receive, one row per Sample. The terms (Series, channel, Window,
`read_window`, regular steps) are defined in
[Concepts](../formal_concepts.md#time-series).

```yaml
dataloaders:
  loaders:
    - name: flights
      type: parquet
      path: "data/flights/*.parquet"
      series:
        series_id_column: flight_id    # the Series of each row
        timestep_column: t             # the time of each step
        channels: [altitude, speed]    # numeric columns, one value per step
        read_window: 64                # rows of each read, set once
        sample: window                 # window | series
        missing_values: fail           # fail (default) | drop_sample
```

| Key | Meaning |
|-----|---------|
| `series_id_column` | The column naming the Series of each row. Required. |
| `timestep_column` | The column ordering the steps: numbers, timestamps or durations. Required. |
| `channels` | The columns holding the values, at least one, by name (no patterns). Required. |
| `read_window` | The rows of each read, at least 2, the same at every read. With `sample: window`, the size of each Window. Required. |
| `sample` | `window`: the Sample is a Window of `read_window` steps; `series`: the Sample is the whole Series. Required. |
| `missing_values` | A null or NaN in a channel: `fail` stops the job; `drop_sample` leaves that Sample out and counts it. |

**Which Sample.**

- `sample: window`, for endless recordings: each Series is cut into
  Windows of `read_window` steps, side by side (no overlap). A Series
  shorter than a Window, and the steps left at the end of a Series that do
  not fill a Window, form no Sample: they are counted and reported.
- `sample: series`, for Series of varied length: each Series is one Sample,
  whatever its length; nothing is dropped. A Series longer than
  `read_window` stays in memory, unfinished, until the next reads complete
  it. Choose `read_window` from the lengths of your Series, for example
  their 99th percentile; the results do not depend on it.

A batch always holds complete Series: a Series is never cut across
batches. The memory needed is set by the longest Series. `batch_size` is
not used on a series loader (each read is `read_window` rows) and stops the
job at startup.

**What the processors receive.** One row per Sample:

| Column | Content |
|--------|---------|
| `<series_id_column>` | The Series id of the Sample. |
| each channel | The values of the Sample in timestep order, as a list: `read_window` values for a Window, the whole Series otherwise. |
| `<timestep_column>_step` | The constant step of the Series, float: in the column's units for numbers, in seconds for timestamps and durations (null for a Series of one step). |
| `<timestep_column>_length` | With `sample: series`, the number of steps of the Series. |
| other columns read | Attributes of the Series: one value per Series, taken from its first row. |

The timestep column itself is not passed on. A column other than the id,
the timestep and the channels must hold one value per Series: one that
varies inside a Series stops the job; list it as a channel, or leave it out
of the columns read.

**Id column.** The Features rows are Samples, identified by the Series id:
the `series_id_column` plays the role of `id_column`, is always written to
the features output, and the output metadata maps the loader to it.
`id_column: <column>` on a series loader stops the job at startup;
`id_column: false` is accepted, and no warning is logged when `id_column`
is absent. In the features output, channels are written as lists of
values, like any source column; leave them out with
`features.outputs.exclude` when only the Features are needed.

**Metrics.** Metrics read the scalar columns of the Samples (attributes,
the step, the Features computed on the Samples, such as the
[Series Features](../metrics/series_features.md)). A channel holds the values
of a whole Sample, not one value per row: a channel named in
`columns.input` of a metrics processor stops the job at startup, for every
loader of the job, and a pattern or an empty `input` leaves the channels
out, with one warning. To count the missing values of the steps, run
Completeness on the step rows in a separate job, with a loader without
`series:`. Representativeness against `normal` or `uniform` needs
`distribution_params` on a series loader, and stops the job at startup
without them: estimated parameters would cut the bins on the first batch,
which may hold a single Series. Give the parameters of each column, or use
`distribution: custom`.

**Embeddings.** [PCA](../metrics/pca.md#series) reads the channels of each
Sample, flattened channel-major (all the steps of the first channel, then of
the next), and needs Samples of one length: Windows, or whole Series
time-normalised to one number of points before DQM-ML, with their duration
as a column.

**Checks.** The job stops, naming the loader and the Series, when:

- a row has no Series id or no timestep;
- a Series comes back after other Series: the rows of a Series must be
  contiguous (see the sort below);
- two steps of a Series have the same timestep;
- the steps of a Series are not regular: every step must equal the first
  one, with no tolerance. Integers, timestamps and durations are compared
  exactly; floats at float precision (relative 1e-9), since steps such as
  0.1 are never exactly equal in floating point. A missing row breaks the
  regular steps, and so does an id reused for several recordings. Run
  Completeness on the step rows for the full counts (in a separate job, see
  Metrics above), and fill the missing data before DQM-ML;
- a channel holds a missing value, with `missing_values: fail`: fill the
  missing data before DQM-ML, or set `missing_values: drop_sample`.

Each Series is sorted by its timestep; the number of Series that needed it
is reported. `filters` and `split` apply to the rows before the Series are
built, and each Sample Selection builds its own Series. A filter by Series
id or by a range of timesteps is safe; a filter on a per-step value (a
phase, a state) leaves holes inside Series, which the regular-step check
then stops on. Durations of Series and time gaps between them are not
measured.

**Counts.** Each Sample Selection reports, in the log and in the metrics
output (one column each):

| Column | Count |
|--------|-------|
| `series_read` | Series read |
| `series_samples` | Samples built |
| `series_reordered` | Series sorted by their timestep |
| `series_longest` | Steps of the longest Series |
| `series_samples_dropped` | Samples left out for missing values (`drop_sample`) |
| `series_short` | With `sample: window`: Series shorter than a Window |
| `series_short_steps` | With `sample: window`: their steps |
| `series_leftover_steps` | With `sample: window`: steps left at the end of Series |

A job with a series loader reserves the processor name `series`.

**Sorting the data once.** The rows of each Series must be contiguous. When
they are not, sort the data by Series id and timestep once, before DQM-ML,
for example with Polars:

```python
import polars as pl

pl.scan_parquet("data/flights/*.parquet").sort("flight_id", "t").sink_parquet("data/flights_sorted.parquet")
```

or with DuckDB:

```sql
COPY (SELECT * FROM 'data/flights/*.parquet' ORDER BY flight_id, t)
TO 'data/flights_sorted.parquet' (FORMAT parquet);
```
