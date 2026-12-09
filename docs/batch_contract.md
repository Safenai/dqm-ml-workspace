# Batch Contract

This document defines the in-memory value model used between data loaders and
processors. It is the contract for the read/write-free design: processors
receive decoded values and never perform I/O.

## Value model

A loader yields row-aligned `pyarrow.RecordBatch` objects. Every cell value
must already be one of the following in-memory representations:

- **Scalar:** `int`, `float`, `bool`, `str`, or `None`.
- **Numeric vector:** a typed array or Arrow list of numbers.
- **Bytes:** raw encoded bytes for a blob that is not decoded by the loader.
- **Decoded image:** a NumPy array with shape `(H, W, 3)`, dtype `uint8`,
  in RGB order.
- **Decoded video clip:** a NumPy array with an explicit shape and dtype
  declared by the loader.
- **Decoded waveform:** a NumPy array with an explicit shape and dtype declared
  by the loader.

No processor may receive a filesystem path, S3 URI, URL, file handle, or
storage configuration. If a value needs decoding, the loader decodes it before
the batch reaches the processor.

## Per-column declaration

Each input column must declare whether its values are:

- `encoded`: raw bytes or a locator that has already been resolved to bytes.
- `decoded`: an in-memory value whose shape and dtype are fixed by the loader.

Processors fail early when a column's declared representation does not match
their expected input type. They do not guess or auto-decode.

## Sample unit

The batch declares one sample unit for all rows:

- `row`: one independent sample per row.
- `window`: one sample per sliding or fixed window.
- `clip`: one sample per video clip.
- `image`: one sample per image.

The sample unit must be preserved end to end so per-sample results can be
joined back to their source records.

## Image decoding contract

Image columns are decoded by the loader into:

- shape: `(height, width, 3)`
- dtype: `uint8`
- channel order: RGB

Processors that consume images receive these arrays directly. They do not open
paths, read bytes, or apply storage prefixes.

## Row alignment

Loaders preserve row order and row count. Processors return results aligned
with the input batch rows. Null or failed values are represented explicitly in
the output, not by dropping rows silently.

## Processor expectations

- `FeaturesProcessor` receives decoded values and returns in-memory features.
- `MetricsProcessor` receives decoded values and returns in-memory metrics.
- `GapProcessor` receives decoded values and returns in-memory gap results.
- No processor may import storage helpers, open files, or resolve paths.
