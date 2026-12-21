# Representativeness

[📄 Config](../config/scenario/representativeness.yaml) · [📖 Docs](../../docs/metrics/representativeness.md)

Validates that the visual features — luminosity, contrast, blur, and entropy — follow a normal distribution. These features are extracted from `image_bytes` in step 3. A column that fails the chi-square or KS test may indicate a preprocessing bug or acquisition artifact affecting those derived features.

## Data Loader

```yaml
# Reads the visual-features output from step 3 (1200 rows).
dataloaders:
  loaders:
    - name: source_dataset
      type: parquet
      path: examples/outputs/story_visual_features.parquet
      id_column: sample_id
      batch_size: 50000
```

## Processor

```yaml
# Tests each numeric feature column against the expected normal distribution.
# Four complementary statistics confirm (or refute) the fit:
#   chi-square, grte, shannon-entropy, kolmogorov-smirnov.
# The bin count controls the sensitivity of the chi-square test.
metrics:
  outputs:
    path: examples/outputs/story_representativeness.parquet
  processors:
    - name: representativeness
      type: representativeness
      columns:
        input: [image_bytes_luminosity, image_bytes_contrast, image_bytes_blur, image_bytes_entropy]
      metrics: [chi-square, grte, shannon-entropy, kolmogorov-smirnov]
      distribution: normal
      histogram:
        bins: 20
```

## Run

```bash
dqm-ml process -p examples/config/scenario/representativeness.yaml
```

> Config: [`examples/config/scenario/representativeness.yaml`](../config/scenario/representativeness.yaml)

## Output

Representativeness test results are written to `examples/outputs/story_representativeness.parquet`:

```python
import pandas as pd

df = pd.read_parquet("examples/outputs/story_representativeness.parquet")
print(df.to_markdown(index=False))
```

Each column is tested against the specified distribution (normal) with four statistics: chi-square, Kolmogorov-Smirnov, Shannon entropy, and GRTE. The table below shows compact results for all four visual features:

| column                 | chi-square p | chi-square interpretation    | KS p    | KS interpretation            | GRTE  | GRTE interpretation     |
|:-----------------------|:-------------|:-----------------------------|:--------|:-----------------------------|:------|:------------------------|
| image_bytes_luminosity | 0            | does_not_follow_distribution | 2.3e-08 | does_not_follow_distribution | 0.084 | low_representativeness  |
| image_bytes_contrast   | 1.3e-155     | does_not_follow_distribution | 4.6e-05 | does_not_follow_distribution | 0.473 | low_representativeness  |
| image_bytes_blur       | 2.4e-88      | does_not_follow_distribution | 0.137   | follows_distribution         | 0.658 | high_representativeness |
| image_bytes_entropy    | 4.7e-248     | does_not_follow_distribution | 1.3e-06 | does_not_follow_distribution | 0.335 | low_representativeness  |

Chi-square rejects the normal distribution for all four features, with p-values far below 0.05. These 1200 images are not one population: they come from three sources whose levels differ, and reserve images are much darker than the others (mean luminosity 0.32 against 0.52, see [Visual Features](visual_features.md)). Luminosity, with two separate modes, fits worst (GRTE 0.084). The KS test runs on a random sample of 60 values per column (`kolmogorov-smirnov_sample_size`): with less data it has less power, and it accepts blur (p = 0.137), the one feature GRTE also rates `high_representativeness` (0.658). Before reading such a departure as a preprocessing bug, check each source on its own (a loader `split` or `filters` on `source`, as in the [Full Pipeline](full_story.md), where every selection, one source and one class, follows the normal distribution): a mixture of sources is not expected to follow one normal distribution.
