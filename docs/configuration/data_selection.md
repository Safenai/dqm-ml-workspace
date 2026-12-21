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
