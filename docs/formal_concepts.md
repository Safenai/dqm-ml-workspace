# Concepts

This page defines the concepts used throughout DQM-ML documentation.

> **Note:** These definitions are under review and will be updated to be consistent with definitions released by ETAIA. They come from the [Confiance.ai program](https://docs.google.com/presentation/d/12bquOoLMtKzVpsgUQeCoytPXDunbCJyzsXMjB3le_4E/edit?slide=id.p12#slide=id.p12) without modification, with one addition: **Embedding**.

## Formal Concepts

These are the theoretical concepts that form the foundation of the data quality methodology.

### Sample

A **Sample** is a collection of **Features** corresponding to one observation or experience that will be inferred by one AI Model. May contain data fields (image, signal, text, numerical values) and metadata fields.

### Feature

A **Feature** refers to information extracted from data associated with each **Sample**. May be raw (acquired image, signal, token) or derived from other features.

### Sample Selection

A **Sample Selection** is a set of samples chosen for processing or analysis. May represent full datasets, filtered subsets, or programmatically defined selections.

See [Data Selection](configuration/data_selection.md) for how sample selections are configured.

### Metric

A **Metric** is a quantitative measure computed on a group of samples from a **Sample Selection**. May be global, feature-level, absolute (single selection), or relative (comparing two selections).

See [Metrics Guide](metrics.md) for available metrics.

### Batch

A **Batch** is a memory-fit subset of a **Sample Selection** used for efficient incremental processing.

### Batch Metric

A **Batch Metric** is an intermediate metric computed on a **Batch**, designed to be aggregated into a final **Metric** without loading all samples at once.

See [Metrics](configuration/metrics.md) for how batch metrics work.

### Domain Gap

A **Domain Gap** is a relative **Metric** comparing two **Sample Selections** (typically training vs. deployment), measuring distributional divergence or mismatch.

See [Domain Gap](metrics/domain_gap.md) for configuration details.

### Embedding

An **Embedding** is a representation of a high-dimensional **Sample** into a lower-dimensional **Feature** of numerical vectors.

See [Image Embedding](metrics/image_embedding.md) for how embeddings are computed.

## Core Concepts

These are DQM-ML-specific concepts that implement the formal framework above.

### Named Sample Selection

In DQM-ML, every **Sample Selection** has a name and is produced by a loader: its rows, narrowed by its filters, or one selection per value of its split. Each one is used to compute **Metrics**, **Features**, or **Domain Gap**, and two of them are compared by a **Domain Gap**. **Data Selection** keeps its general meaning: choosing the data of a dataset.

See [Data Selection](configuration/data_selection.md) for configuration details.

### Processor

A **Processor** is a set of tools that process **Batches** or **Samples** to compute **Features**, **Metrics**, or **Domain Gaps**.

See [Configuration Guide](configuration/overview.md) for how processors are configured.

## Time Series

These concepts apply to a loader that reads time Series. They follow the
[kcai-data-sampling terminology](https://safenai.github.io/kcai-data-sampling/terminology.html#time-series-the-sample-is-a-window),
which defines the same series, window and channels: a term used by both
tools means the same thing in both. DQM-ML is a reader: it reads Series
and builds its Samples from them, it does not generate samples for a
model, nor cut overlapping Windows (see
[how windows are cut](https://safenai.github.io/kcai-data-sampling/terminology.html#how-windows-are-cut)
for stride and overlap).

See [Time Series](configuration/data_selection.md#36-time-series) for how a
series loader is configured.

### Series

A **Series** is one whole recording: the values of its **channels** at each
of its steps, in time order, with an id (the Series id). DQM-ML reads one
step per row: a column holds the Series id, a column the time of the step,
and one column per channel; the rows of a Series follow each other.

### Channel

A **channel** is one quantity recorded at every step of a Series (an
altitude, a speed, a temperature): a numeric column of the step rows.

### Regular Steps

The steps of a Series are **regular** when the time between two steps is
the same everywhere in the Series. DQM-ML reads only Series with regular
steps; the derivatives and the integral of the
[Series Features](metrics/series_features.md) use that constant step.

### Window

A **Window** is a run of consecutive steps of one Series, over its
channels. Windows cut by DQM-ML follow each other without overlap.

### Read Window

`read_window` is the number of rows DQM-ML reads at each read of a series
loader, the same at every read. With `sample: window` it is also the length
of each Window.

### Sample of a Time Series

On a series loader, a **Sample** is one of:

- **a Window** (`sample: window`), for an endless recording: each Series is
  cut into Windows of `read_window` steps;
- **the whole Series** (`sample: series`), for Series of varied length: a
  Series longer than `read_window` is kept until the next reads complete
  it.

Each Sample gives one row to the processors and one row of the features
output, which carries the Series id: results are joined back to the data by
Series.
