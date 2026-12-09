# Release Notes

## v2.1.0-rc1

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
