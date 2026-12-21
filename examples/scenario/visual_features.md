# Visual Features

[📄 Config](../config/scenario/visual_features.yaml) · [📖 Docs](../../docs/metrics/visual_features.md)

Extracts per-image quality indicators (luminosity, contrast, blur, entropy) from the synthetic 32×32 images. The output columns can be consumed downstream by Diversity or Representativeness processors.

## Data Loader

```yaml
# This loader reads the image dataset (1200 rows), not the tabular one.
# Image bytes columns are auto-detected; no mode declaration needed.
dataloaders:
  loaders:
    - name: source_dataset
      type: parquet
      path: examples/data/samples_with_images.parquet
      id_column: sample_id
      batch_size: 500
```

## Feature Extraction

```yaml
# Results are written to a separate parquet file, preserving select
# metadata columns alongside the computed visual features.
features:
  outputs:
    path: examples/outputs/story_visual_features.parquet
    include:
      - sample_id
      - class_id
      - class_name
      - source

  processors:
    - name: visual_features
      type: image_features
      columns:
        input: [image_bytes]
      features: [luminosity, contrast, blur, entropy]
      grayscale: true         # kept for compatibility, no effect
      normalize: true         # compute on gray / 255, so values are on [0, 1]
      histogram:
        bins: 256             # bins for the entropy computation
      laplacian_kernel: 3x3   # kernel size for the blur detector
```

## Run

```bash
dqm-ml process -p examples/config/scenario/visual_features.yaml
```

> Config: [`examples/config/scenario/visual_features.yaml`](../config/scenario/visual_features.yaml)

## Output

Metadata columns (from `include`) are written to `examples/outputs/story_visual_features.parquet` alongside the per-image feature values. Preview the first 5 rows:

```python
import pandas as pd

df = pd.read_parquet("examples/outputs/story_visual_features.parquet")
print(df.head(5).to_markdown(index=False))
```

The output includes the metadata columns (from `include`), the per-image visual feature columns computed by the processor and the `selection` each row belongs to.

|   sample_id |   class_id | class_name   | source   |   image_bytes_luminosity |   image_bytes_contrast |   image_bytes_blur |   image_bytes_entropy | selection      |
|------------:|-----------:|:-------------|:---------|-------------------------:|-----------------------:|-------------------:|----------------------:|:---------------|
|           0 |          2 | giraffe      | reserve  |                 0.306955 |               0.183253 |           0.665189 |               7.29833 | source_dataset |
|           1 |          2 | giraffe      | safari   |                 0.519248 |               0.211352 |           0.916572 |               7.52972 | source_dataset |
|           2 |          1 | lion         | safari   |                 0.525682 |               0.21735  |           0.934558 |               7.59057 | source_dataset |
|           3 |          0 | elephant     | safari   |                 0.542425 |               0.20697  |           0.892766 |               7.51953 | source_dataset |
|           4 |          2 | giraffe      | reserve  |                 0.310838 |               0.185328 |           0.683858 |               7.32012 | source_dataset |

Aggregating by acquisition source reveals systematic differences:

| source   | luminosity (μ) | contrast (μ) | blur (μ) | entropy (μ) |
|:---------|---------------:|-------------:|---------:|------------:|
| zoo      | 0.522          | 0.205        | 0.855    | 7.532       |
| safari   | 0.526          | 0.214        | 0.929    | 7.576       |
| reserve  | 0.316          | 0.181        | 0.665    | 7.311       |

Reserve images are notably darker (luminosity 0.316) than zoo (0.522) and safari (0.526), with the lowest contrast (0.181), the lowest blur value (0.665: blur is the variance of the Laplacian, so a lower value means less fine detail) and the lowest entropy (7.311 bits). Zoo and safari images are close on every feature, safari slightly ahead in contrast, blur and entropy. These per-source profiles show that acquisition conditions imprint measurable signatures on pixel-level statistics — downstream diversity or representativeness processors can exploit these to detect environment-specific quality issues.
