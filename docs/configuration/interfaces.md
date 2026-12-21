## 1. Interfaces — What You Can Compute

DQM-ML provides 3 interfaces, each corresponding to a distinct function in the data quality methodology:

| Interface | Purpose | Output |
|-----------|---------|--------|
| `features` | Compute a **Feature** on each **Sample** (e.g., image luminosity, embeddings) | One row per sample, enriched with new columns |
| `metrics` | Compute a **Metric** on a **Sample Selection** (e.g., completeness, diversity) | One row per selection (or per-column scores) |
| `gap` | Compute a **Domain Gap** between 2 **Sample Selections** (e.g., MMD, FID) | One row per pair of selections |

### Interface Configuration

Each interface groups optional shared configuration with a list of processors:

```yaml
<interface>:      # features, metrics, or gap
  storage:        # optional — storage backend (overrides global)
    ...
  compute:        # optional — replaces only the keys written (see below)
    ...
  errors:         # optional — the keys each interface accepts are listed below
    ...
  outputs:        # optional — where to save results (see Outputs below)
    path: "output/..."
  processors:     # list of processor configurations
    - name: ...
      type: ...
```

> Interface-level `storage`, `compute`, and `errors` override the corresponding [global configuration](global.md) for all processors within that interface.

Each interface accepts only the `compute` and `errors` keys its processors
read:

| Interface | `compute` | `errors` |
|-----------|-----------|----------|
| `features` | `seed`, `threads`, `device`, `max_memory` | `default`, `max_failure_rate`, `images.*`, `tabular.on_missing_column` |
| `metrics` | `seed`, `threads` | `default`, `tabular.on_missing_column` |
| `gap` | `seed`, `threads` | `default`, `tabular.on_missing_column` |

Any other key stops the job at startup with a message naming the key and
where to set it instead: `log_level` and `progress_bar` apply to the whole
job (root `compute`); `errors.tabular.on_file_not_found` is read by the
loaders (root `errors`). See [Columns](processors.md#22-columns) for what
`tabular.on_missing_column` does with an input column some selections
lack.

`gap` also accepts `compute.device` but ignores it, with a warning that it
has no effect: the gap processors run on CPU only.

### Outputs

Each interface optionally defines an `outputs` section controlling where and how results are saved:

```yaml
features:
  outputs:
    path: "output/features.parquet"          # file path
    include: ["sample_id", "class"]          # columns to include from source data (features only)
    exclude: ["meta_*"]                      # columns to exclude from source (wildcard supported)
```

`include` and `exclude` select the source columns written next to the
generated features; the generated features are always written. Each
loader's `id_column` (see [Data Selection](data_selection.md#31-data-loaders))
is always written too, whatever `include`; an `exclude` that matches it is
refused at startup. When loaders name their id column differently, each
name is a column, null for the rows of the other loaders, and the file
metadata key `dqm_ml.id_columns` maps each loader to its id column (JSON).
A loader with `id_column: false` (or none) has no entry there, and its rows
carry no id.

```yaml
metrics:
  outputs:
    path: "output/metrics.parquet"
```

```yaml
gap:
  outputs:
    path: "output/gap_{}-{}.parquet"         # {source}_{target} inserted for pairwise
    pairwise: true                           # add a <source>_<target> column, source_target (default: true)
```

> See [Metrics](metrics.md) and [Gap](gap.md) for the per-selection and per-pair output formats.
