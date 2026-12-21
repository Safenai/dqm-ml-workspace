# Release Notes

## v2.1.1

DQM-ML reads time Series, and the metrics follow better practices: results
no longer depend on how rows fall into batches, image features and gap
scores match their documentation, and every processor checks its input
columns the same way.

### Highlights

- Time Series: a loader with a `series` block reads its rows as the steps
  of Series and gives one Sample per Window or per whole Series.
  `series_features` (statistics, derivatives, integral), `fourier` (Fourier
  magnitudes) and `pca` on the channels turn Samples into features and
  embeddings for the metrics and the domain gap; `angle` writes the sine
  and cosine of angle columns.
- Representativeness estimates the target's parameters from all the data,
  or takes them from `distribution_params`; `distribution: custom` runs a
  two-sample chi-square, so the reference is read as a sample.
- `image_features`: entropy in bits, gray levels scaled by 255 for every
  image, blur without a dark frame at the border. `wasserstein_1d` counts
  the values outside its range in the edge bins.
- One rule for the input columns of every processor, checked at startup;
  the root `storage` is the default of every loader, as documented.
- `text_tokens` gains `log1p`, `binary` and `tfidf` modes and a `norm`;
  a `distribution` range can set its own `bins`; a loader can set
  `id_column: false`.

### Documentation

- New pages: *Running without network*, *Angle*, the time Series concepts
  and a Series section of the PCA page; a new example measures the gap
  between two sets of Series.
- One term per notion across the documentation, the schema and the
  messages; every configuration example is valid and sets `id_column`.

### Notes for Users

This release has breaking changes against 2.1.0:

- `representativeness` no longer has `mean_std_estimation`: a
  configuration that sets it stops at startup with what to write instead.
  The parameters come from `distribution_params` when given, else from all
  the data. Results of the former `from_first_batch` default cannot be
  reproduced.
- `features_embeddings` is renamed `image_embedding`: the former name still
  runs, with a warning, and will be removed in the next release. The plugin
  registry lists `image_embedding` only.
- A loader without `id_column` logs a warning: `id_column` will be required
  in the next release; set it, or `id_column: false` to run without
  traceability.
- A `metrics` input column missing from the data now stops the job at
  startup, and a column that only some loaders have stops it under the
  default `fail_fast` (set `errors.tabular.on_missing_column: silent_fail`
  to keep it running). A configuration with an S3 root `storage` now reads
  its loaders without their own `storage` from S3.
- Some results change: `representativeness` with `normal` / `uniform`
  (chi-square, GRTE, KS) and with `custom` (chi-square), `image_features`
  (entropy and blur in every case, luminosity and contrast with the
  default `normalize: true`) and `wasserstein_1d` when values fall outside its range.
  Recompute stored values and thresholds; see the
  [Changelog](CHANGELOG.md).

## v2.1.0

Encoders turn tabular columns and texts into embeddings, the domain gap
works on any embedding, and the configuration is cleaned up: every key does
what its documentation says, and mistakes stop the job at startup rather
than after the data is read.

### Highlights

- Encoders turn tabular columns and texts into vectors for the domain gap:
  PCA with parameters given inline, t-SNE on a map you built, and three text
  encoders (token counts, hashed n-grams, a pretrained sentence model).
- The domain gap works on any embedding: `cmd` compares moments per
  embedding dimension, several gap processors in one job keep their own
  batch statistics (they were shared), and `dataloaders.pairs` chooses which
  selections the gap processors compare.
- The Distribution processor writes histograms on declared ranges or
  explicit bin edges, with the share of values per bin, and
  Representativeness compares data with reference histograms given inline
  in the configuration (`distribution: custom`).
- `decoders` replaces `sample_path`: the loaders read the images, from bytes
  or paths, with an image mode shared by every processor.
- Many fixes to error handling, column selection, loaders and metrics (see
  the [Changelog](CHANGELOG.md)).

### Documentation

- Metric pages updated: cost of each gap metric by embedding width, clearer
  score scales.
- New pages for each encoder and for the Distribution processor; examples
  reworked on generated data.

### Notes for Users

This release has breaking changes against 2.0.2:

- `sample_path` must be renamed to `decoders` (add `type: image`); the
  [Changelog](CHANGELOG.md) shows the change.
- Images are read through the loader's `storage`, no longer through the
  `features` storage: a job reading images from S3 sets the storage on its
  loaders.
- `compute.threads` no longer defaults to 4: it is unset, and when set it
  caps the CPU threads of the whole job.
- Some configurations that ran in 2.0.2 now stop at startup with a message
  naming the key, for example: a metrics input column missing from the data
  (now `fail_fast` by default, as documented), an unknown metric or
  evaluator name, `domain_gap` with several input columns (but `cmd`),
  `from_all_data`, `prefix`/`suffix` on processors that ignored them, and
  interface `compute` or `errors` keys that the interface does not read.
- Some results change: `cmd` scores, `representativeness` Shannon entropy,
  `per_batch` and `uniform` histograms, `completeness` with several
  processors, and `image_features` on RGB images (BT.709 by default). See
  the [Changelog](CHANGELOG.md).
