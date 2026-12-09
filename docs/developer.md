# Developer guide 


## Setup dev environment, and contribute to DQM-ML

[Setup and Contribution Guide](./contributing.md)

## What is currently planned

The [Roadmap](./ROADMAP.md), do not hesitate to propose adjustments

## Changelog

For a detailed list of changes, see the [Changelog](./CHANGELOG.md).

## Embedding columns: float32 storage, float64 computation

Processors that emit or consume embeddings (one numerical vector per
sample) follow one rule:

- **Emit `FixedSizeList<float32>`.** Compute in float64 if needed, then
  cast once when building the output array.
- **Consume through `dqm_ml_core.utils.vectors.to_float64_matrix`.** It
  turns any numeric fixed-size list column into a new `(N, D)` float64
  matrix, honours slices, and raises a clear error on null rows or values.
- **Never accumulate in the input type.** Convert before summing,
  multiplying or decomposing: float32 sums lose the variance of offset
  data (`sum_sq / n - mean²` cancels to rounding error).
- **Keep stored rows compact.** When a processor must keep the vectors
  themselves (as the domain gap does for kernel metrics), store them in
  their input type and convert when the metric runs.

Scalar feature columns and metric outputs are not concerned; they stay
float64.

## Testing

- [Testing Strategy](./testing.md) — Test organization, directory structure, and how to add new tests
- [Packaging Tests](./packaging-tests.md) — Tests that validate package installation in isolated environments

## Packages documentations

- [Core](./packages/dqm-ml-core.md)
- [Job](./packages/dqm-ml-job.md)
- [Images](./packages/dqm-ml-images.md)
- [PyTorch](./packages/dqm-ml-pytorch.md)
- [CLI](./packages/dqm-ml.md)

# Tests reports 

- [Results](./reports/pytest/pytest_report.html)
- [Coverage](./reports/htmlcov/coverage_report.html)
- [Performance](./TBD1.md)