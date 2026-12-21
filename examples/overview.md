# Tutorials and Examples

## Fictive Scenario

You are assembling a 4-class animal image dataset (elephant, lion, giraffe, zebra) from three acquisition environments:

- **Zoo** — enclosure photos with bars, fences, and artificial backgrounds. Closer shots at consistent distances. Zoo keepers track quality, so null rates are low.
- **Safari** — drive-through safari park. Vehicle-based photos in open, managed landscapes. Overhead sunlight and vehicle movement produce higher variability and motion blur.
- **Reserve** — game reserve / conservancy. Tourist photos in fully wild conditions. Long distances, heat haze, camera shake, and variable light create the least consistent quality and the highest null rate.

Each environment has a distinct visual profile that the pipeline measures and compares. Each source contributes metadata (quality scores, class labels, source tags) and image data. You need to:

1. [**Completeness**](scenario/completeness.md) — verify every sample has non-null quality scores
2. [**Image Features**](scenario/visual_features.md) — extract per-image luminosity, contrast, blur, entropy
3. [**Embeddings**](scenario/embeddings.md) — compute deep feature vectors for distribution analysis
4. [**Diversity**](scenario/diversity.md) — check class balance and category spread across sources
5. [**Representativeness**](scenario/representativeness.md) — validate that image features follow expected distributions
6. [**Domain Gap (Split)**](scenario/domain_gap_split.md) — measure distribution shift between zoo, safari, and reserve subsets
7. [**Domain Gap (Filter)**](scenario/domain_gap_filter.md) — compare safari vs reserve images directly
8. [**Domain Gap (Split + Filter)**](scenario/domain_gap_split_filter.md) — combine both strategies for per-class analysis
9. [**Full Pipeline**](scenario/full_story.md) — run all metrics end-to-end in a single pipeline

Each example page shows the relevant config with inline explanations and a ready-to-run CLI command.

## Prerequisites

```bash
# Generate the required data files (run once):
python examples/script/generate_data.py
```

> See the generation script at [`examples/script/generate_data.py`](script/generate_data.py).

This creates these files in `examples/data/`:

| File | Rows | Content |
|------|------|---------|
| `large_test_2m.parquet` | 2,000,000 | Tabular: quality scores, class labels, ~5 % nulls |
| `samples_with_images.parquet` | 1,200 | Small synthetic images (32×32 PNG bytes) + metadata |
| `texts.parquet` | 3,000 | Short synthetic incident reports, split train/test/val (tokenizer examples) |
| `embeddings.parquet` | 6,000 | A 16-wide embedding of six class clusters, split train/test/val; half of `val` is a seventh, unseen cluster (t-SNE examples) |
| `tabular.parquet` | 100,000 | Null-free tabular scores, split train/test; `test` is brighter and more contrasted, blur and sharpness are unchanged (PCA and gap examples) |
| `tsne_map.pkl` | — | An openTSNE map built on 1,000 training rows of `embeddings.parquet` (t-SNE example); written only when openTSNE is installed (`dqm-ml[encoders]`) |
| `series.parquet` | 4,000 | 500 climbs (time Series of `altitude` and `speed`), split train/test, each resampled to 8 points and standardized per climb, with its duration; `test` climbs gain their altitude earlier (PCA on Series example) |

## Running a Config

```bash
dqm-ml process -p examples/config/scenario/<config_name>.yaml
```

Or run the full pipeline:

```bash
dqm-ml process -p examples/config/scenario/full_story.yaml
```

> See the full pipeline config at [`examples/config/scenario/full_story.yaml`](config/scenario/full_story.yaml).

## Feature Examples

Outside the scenario, each config in `examples/config/` shows one feature on
the generated data:

| Config | What it shows | Reads | Needs |
|--------|---------------|-------|-------|
| `completeness.yaml` | Null rates per column | `large_test_2m.parquet` | — |
| `representativeness.yaml` | Columns checked against a normal distribution | `large_test_2m.parquet` | — |
| `distribution_reference.yaml` | Histograms of the training rows, to use as a reference | `large_test_2m.parquet` | — |
| `representativeness_custom.yaml` | Test and validation rows checked against reference histograms given inline | `large_test_2m.parquet` | — |
| `pca_gap.yaml` | PCA projection with inline parameters, then `cmd` and `mmd_linear` gaps | `tabular.parquet` | `dqm-ml[encoders]` |
| `tabular_gap.yaml` | Two PCA encoders, one gap each: a photometric shift found, no focus shift | `tabular.parquet` | `dqm-ml[encoders]` |
| `series_pca_gap.yaml` | Time Series resampled to one length by the user, each read as one Sample, projected with PCA, then gaps | `series.parquet` | `dqm-ml[encoders]` |
| `tsne_apply.yaml` | Every row placed on a t-SNE map built beforehand | `embeddings.parquet`, `tsne_map.pkl` | `dqm-ml[encoders]` |
| `text_tokens.yaml` | Gap on the token shares of a built-in tokenizer | `texts.parquet` | `dqm-ml[encoders]` |
| `text_hashing.yaml` | Gap on hashed words and word pairs | `texts.parquet` | `dqm-ml[encoders]` |
| `text_embedding.yaml` | Gap on a pretrained sentence embedding (downloads about 140 MB on first run) | `texts.parquet` | `dqm-ml[pytorch]` |
| `config_v2.yaml` | A full configuration reading from S3 with a GPU (reference, not runnable as is) | S3 | all |

```bash
dqm-ml process -p examples/config/<config_name>.yaml
```
