# Domain Gap (Split + Filter)

[📄 Config](../config/scenario/domain_gap_with_split_and_filter.yaml) · [📖 Docs](../../docs/metrics/domain_gap.md)

Filters to the zoo source only, then splits by `class_name` without restricting values — all four animal classes (elephant, giraffe, lion, zebra) are carried through. Wasserstein-1D compares every class pair, producing 6 pairwise distances that answer: within the zoo environment, how separable are the four species in embedding space?

## Data Loader with Filter and Split

```yaml
# Filter to zoo only (one controlled environment), then split by all
# class_name values. The pipeline creates four groups:
#   zoo/elephant, zoo/giraffe, zoo/lion, zoo/zebra
dataloaders:
  loaders:
    - name: zoo
      type: parquet
      path: examples/data/samples_with_images.parquet
      id_column: sample_id
      batch_size: 500
      filters:                  # keep only zoo-source images
        - column: source
          values: [zoo]
      split:                    # then split by class (no values = all)
        by: class_name
```

## Feature Extraction

```yaml
features:
  outputs:
    path: examples/outputs/story_domain_gap_split_filter_features.parquet
    include:
      - sample_id
      - source
      - class_name
  processors:
    - name: embedding
      type: features_embeddings
      columns:
        input: [image_bytes]
      model:
        arch: resnet18
        n_layer_feature: -2
      infer:
        batch_size: 32
        width: 64
        height: 64
        norm_mean: [0.485, 0.456, 0.406]
        norm_std: [0.229, 0.224, 0.225]
```

## Gap Computation

```yaml
# Wasserstein-1D (Earth Mover's Distance) compares every pair of groups.
# This isolates per-class distribution shift within a single source —
# e.g., how far zoo elephants are from zoo giraffes in embedding space.
gap:
  outputs:
    path: examples/outputs/story_gap_split_filter.parquet
  processors:
    - name: wasserstein_gap
      type: domain_gap
      columns:
        input: [image_bytes_embedding]
      distance:
        metric: wasserstein_1d
      summary:
        histogram:
          range: [-0.5, 7.0]   # ResNet-18 embeddings are >= 0; the 64 dimensions read stay below 7
```

## Run

```bash
dqm-ml process -p examples/config/scenario/domain_gap_with_split_and_filter.yaml
```

> Config: [`examples/config/scenario/domain_gap_with_split_and_filter.yaml`](../config/scenario/domain_gap_with_split_and_filter.yaml)

## Output

Two files are written to `examples/outputs/`:

- `story_domain_gap_split_filter_features.parquet` — per-image embeddings with source/class labels
- `story_gap_split_filter.parquet` — Wasserstein score between every class pair (6 pairs)

```python
import pandas as pd

df = pd.read_parquet("examples/outputs/story_gap_split_filter.parquet")
print(df.to_markdown(index=False))
```

The gap output has 6 rows — one for each unordered class pair within the zoo environment:

|   wasserstein_1d |   wasserstein_1d_dims |   wasserstein_1d_outside_source |   wasserstein_1d_outside_target | selection_source   | selection_target   | source_target            |
|-----------------:|----------------------:|--------------------------------:|--------------------------------:|:-------------------|:-------------------|:-------------------------|
|        0.0786105 |                    64 |                               0 |                               0 | zoo_giraffe        | zoo_lion           | zoo_giraffe_zoo_lion     |
|        0.0561344 |                    64 |                               0 |                               0 | zoo_giraffe        | zoo_elephant       | zoo_giraffe_zoo_elephant |
|        0.107005  |                    64 |                               0 |                               0 | zoo_giraffe        | zoo_zebra          | zoo_giraffe_zoo_zebra    |
|        0.0691344 |                    64 |                               0 |                               0 | zoo_lion           | zoo_elephant       | zoo_lion_zoo_elephant    |
|        0.101341  |                    64 |                               0 |                               0 | zoo_lion           | zoo_zebra          | zoo_lion_zoo_zebra       |
|        0.0749136 |                    64 |                               0 |                               0 | zoo_elephant       | zoo_zebra          | zoo_elephant_zoo_zebra   |

`wasserstein_1d_dims` is the number of embedding dimensions compared (the first 64). `wasserstein_1d_outside_source` and `wasserstein_1d_outside_target` are the shares of values outside `summary.histogram.range`, clipped into the edge bins: 0 here, as the range is set to the scale of these embeddings (with the default `[-3.0, 3.0]`, about 2.5 % of the values fall outside and a warning is logged).

These 6 distances can be visualised as a 4 × 4 heatmap, where each cell shows the Wasserstein-1D distance between a pair of classes (the diagonal is zero). The heatmap makes it easy to spot which classes overlap in embedding space (low values) and which are well separated (high values). In this scenario, the pairs with `zoo_zebra` show the strongest separation — `zoo_giraffe → zoo_zebra` (0.107) and `zoo_lion → zoo_zebra` (0.101) — while `zoo_giraffe → zoo_elephant` (0.056) and `zoo_lion → zoo_elephant` (0.069) are the most overlapping pairs. A Wasserstein score near 0 would indicate complete distribution overlap. All the pairs stay between 0.05 and 0.11 in this dataset: the embedding space preserves some class-specific signal, but the four species are not strongly separable from appearance alone within a single environment.
