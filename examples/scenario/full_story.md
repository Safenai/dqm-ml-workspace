# Full Pipeline

[📄 Config](../config/scenario/full_story.yaml) · [📖 Docs](../overview.md)

End-to-end pipeline combining all metric types on the synthetic images dataset. Runs visual feature extraction, deep embeddings, completeness, diversity, representativeness, and three domain-gap metrics (FID, MMD-RBF, Wasserstein-1D) in a single `dqm-ml process` invocation.

## Data

1200 synthetic images across 4 classes (elephant, lion, giraffe, zebra) and 3 sources (zoo, safari, reserve), with source-dependent null rates in `quality_score` (zoo 2%, safari 8%, reserve 15%) and distinct pixel-generation parameters per source.

## Data Loaders

Three loaders partition the image dataset by acquisition source, then split each source by animal class. This creates 6 selections — `safari_elephant`, `safari_zebra`, `reserve_elephant`, `reserve_zebra`, `zoo_elephant`, `zoo_zebra` — each flowing through every downstream processor.

```yaml
dataloaders:
  loaders:
    - name: safari
      type: parquet
      path: examples/data/samples_with_images.parquet
      id_column: sample_id
      batch_size: 500
      filters:
        - column: source
          values: [safari]
      split:
        by: class_name
        values: [elephant, zebra]

    - name: reserve
      type: parquet
      path: examples/data/samples_with_images.parquet
      id_column: sample_id
      batch_size: 500
      filters:
        - column: source
          values: [reserve]
      split:
        by: class_name
        values: [elephant, zebra]

    - name: zoo
      type: parquet
      path: examples/data/samples_with_images.parquet
      id_column: sample_id
      batch_size: 500
      filters:
        - column: source
          values: [zoo]
      split:
        by: class_name
        values: [elephant, zebra]
```

## Feature Extraction

Two feature processors run sequentially: first `image_features` computes per-image quality indicators, then `features_embeddings` extracts 512-d deep feature vectors.

```yaml
features:
  outputs:
    path: examples/outputs/story_full_story_features.parquet
    include:
      - sample_id
      - source
      - class_name

  processors:
    - name: visual_features
      type: image_features
      columns:
        input: [image_bytes]
      features: [luminosity, contrast, blur, entropy]
      grayscale: true
      normalize: true
      histogram:
        bins: 256
      laplacian_kernel: 3x3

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

### Features Output

Per-sample visual features and embeddings (605 rows — images that loaded successfully from the 6 selections):

| Feature | Safari (n=185) | Reserve (n=219) | Zoo (n=201) |
|---|---|---|---|
| Luminosity (mean ± std) | 0.528 ± 0.019 | 0.319 ± 0.019 | 0.525 ± 0.020 |
| Contrast (mean ± std) | 0.214 ± 0.004 | 0.182 ± 0.005 | 0.205 ± 0.004 |
| Blur (mean ± std) | 0.923 ± 0.047 | 0.668 ± 0.044 | 0.851 ± 0.045 |
| Entropy (mean ± std) | 7.576 ± 0.027 | 7.314 ± 0.048 | 7.529 ± 0.025 |

The three sources show the visual profiles of the generator parameters (pixel mean and spread per source):
- **Reserve** samples are drawn darker and with a narrower spread: the lowest luminosity, contrast, blur and entropy.
- **Safari** samples have the widest spread: the highest contrast, blur and entropy.
- **Zoo** samples are close to safari on every feature, slightly lower in contrast, blur and entropy.

## Metrics Computation

Three metric processors consume the extracted feature columns along with pre-existing metadata. Completeness checks both generated visual features and the pre-existing `quality_score` (which carries source-dependent nulls); representativeness validates visual feature distributions against a normal reference; diversity measures class balance within each selection.

```yaml
metrics:
  outputs:
    path: examples/outputs/full_story_metrics.parquet
  processors:
    - name: completeness
      type: completeness
      columns:
        input: [quality_score, image_bytes_luminosity, image_bytes_contrast, image_bytes_blur, image_bytes_entropy]
      include_per_column: true
      include_overall: true

    - name: diversity
      type: diversity
      columns:
        input: [class_name]
      metrics: [simpson, gini, shannon, richness]

    - name: representativeness
      type: representativeness
      columns:
        input: [image_bytes_luminosity, image_bytes_contrast, image_bytes_blur, image_bytes_entropy]
      metrics: [chi-square, grte, shannon-entropy, kolmogorov-smirnov]
      distribution: normal
      histogram:
        bins: 20
```

### Metrics Output

| Selection | Count | Completeness<br>Overall | Completeness<br>`quality_score` | Diversity<br>Richness | Diversity<br>Shannon |
|---|---|---|---|---|---|
| `safari_elephant` | 86 | 0.993 | 0.965 | 1 | -0 |
| `safari_zebra` | 99 | 0.988 | 0.939 | 1 | -0 |
| `reserve_elephant` | 104 | 0.965 | 0.827 | 1 | -0 |
| `reserve_zebra` | 115 | 0.960 | 0.800 | 1 | -0 |
| `zoo_elephant` | 103 | 0.994 | 0.971 | 1 | -0 |
| `zoo_zebra` | 98 | 0.996 | 0.980 | 1 | -0 |

**Completeness** — The `quality_score` column shows source-dependent missingness that mirrors the engineered null rates: reserve (15% null → ~0.80–0.83 completeness), safari (8% null → ~0.94–0.97), zoo (2% null → ~0.97–0.98). Generated feature columns (luminosity, contrast, blur, entropy) are always present after pipeline generation, so their per-column completeness is 1.0 across all selections, and the overall completeness is the mean of the five columns.

**Diversity** — Each selection is filtered to a single class (the split key), yielding trivial per-selection diversity (richness=1, Shannon entropy ≈ 0). Diversity becomes meaningful when comparing selections with mixed classes or examining cross-selection distributions.

**Representativeness** — Analyzes all 4 visual feature columns (listed in `_metadata.columns_analyzed`); `_metadata.total_samples` (344–460 across selections) counts the values tested, rows × 4 columns. Each selection is one source and one class, a single population: chi-square (p-values 0.17–0.97), KS (0.34–0.995) and GRTE (0.76–0.95, "high_representativeness") all find every feature of every selection to follow the normal distribution, its mean and standard deviation estimated from all the rows of the selection. Tested on the whole dataset, where the three sources mix, the same features do not (see [Representativeness](representativeness.md)).

## Gap Computation

Three domain-gap processors each use a different distance metric, comparing the embedding vectors across all 6 selections (15 pairwise combinations each).

```yaml
gap:
  outputs:
    path: examples/outputs/full_story_gap.parquet
  processors:
    - name: fid_gap
      type: domain_gap
      columns:
        input: [image_bytes_embedding]
      distance:
        metric: fid
        epsilon: 1e-6

    - name: mmd_rbf_gap
      type: domain_gap
      columns:
        input: [image_bytes_embedding]
      distance:
        metric: mmd_rbf
        kernel_params:
          gamma: 1.0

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

### Gap Output (pivoted, sorted by FID descending)

| Source | Target | FID | MMD-RBF | Wasserstein-1D |
|---|---|---|---|---|
| `safari_elephant` | `reserve_zebra` | 154.2 | 0.0204 | 0.210 |
| `safari_elephant` | `reserve_elephant` | 130.6 | 0.0213 | 0.191 |
| `reserve_elephant` | `zoo_zebra` | 115.9 | 0.0199 | 0.194 |
| `reserve_zebra` | `zoo_elephant` | 107.1 | 0.0185 | 0.169 |
| `reserve_elephant` | `zoo_elephant` | 104.4 | 0.0194 | 0.171 |
| `safari_zebra` | `reserve_zebra` | 100.3 | 0.0188 | 0.169 |
| `safari_zebra` | `reserve_elephant` | 99.1 | 0.0198 | 0.174 |
| `reserve_zebra` | `zoo_zebra` | 95.2 | 0.0190 | 0.165 |
| `safari_elephant` | `zoo_zebra` | 91.2 | 0.0219 | 0.154 |
| `safari_elephant` | `zoo_elephant` | 53.8 | 0.0214 | 0.102 |
| `safari_elephant` | `safari_zebra` | 45.6 | 0.0217 | 0.091 |
| `safari_zebra` | `zoo_zebra` | 42.5 | 0.0203 | 0.086 |
| `zoo_elephant` | `zoo_zebra` | 38.7 | 0.0199 | 0.075 |
| `reserve_elephant` | `reserve_zebra` | 33.4 | 0.0183 | 0.074 |
| `safari_zebra` | `zoo_elephant` | 32.9 | 0.0198 | 0.057 |

FID and Wasserstein-1D rank the pairs alike; MMD-RBF does not:

- **FID** provides the widest dynamic range (33–154) and clearest separation between categories. The 8 pairs between a reserve selection and another source rank highest (FID 95–154), reflecting the darker reserve images. Same-source, different-species pairs score lowest (33–46), along with some zoo↔safari pairs (33–91): zoo and safari images are close.
- **MMD-RBF** (γ=1.0) shows minimal variation (0.018–0.022) across all pairs — the fixed kernel bandwidth is insensitive to these embedding distributions.
- **Wasserstein-1D** follows the FID ranking (0.057–0.210) with moderate separation.

**Actionable insight**: For this dataset, FID alone suffices to detect and rank domain gaps. MMD-RBF with the default γ=1.0 adds no discriminative power; tuning γ via median heuristic or using multiple kernel bandwidths would improve sensitivity.

## Run

```bash
dqm-ml process -p examples/config/scenario/full_story.yaml
```

> Config: [`examples/config/scenario/full_story.yaml`](../config/scenario/full_story.yaml)

## Output Files

| File | Rows | Description |
|---|---|---|
| `story_full_story_features.parquet` | 605 | Per-image visual features + embeddings |
| `full_story_metrics.parquet` | 6 | Per-selection completeness, diversity, representativeness |
| `full_story_gap.parquet` | 45 | Pairwise gap (3 processors × 15 pairs) |

```python
import pandas as pd

features = pd.read_parquet("examples/outputs/story_full_story_features.parquet")
metrics = pd.read_parquet("examples/outputs/full_story_metrics.parquet")
gap = pd.read_parquet("examples/outputs/full_story_gap.parquet")
```
