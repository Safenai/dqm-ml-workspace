# Metrics Guide

DQM-ML provides three **Interfaces** of processors to assess different aspects of data quality. This guide helps you choose the right interface and metric for your needs.

> **See also:** [Concepts](formal_concepts.md) for definitions of **Metric**, **Domain Gap**, **Batch Metric**, and related terminology used throughout this page.

## Quick Decision Guide

Not sure which metric you need? Use this guide:

| If you need to... | Use this Interface | Use this metric | Complexity |
|-------------------|--------------------|-----------------|------------|
| **Find missing values** | **Metrics** | [Completeness](metrics/completeness.md) | Low (CPU only) |
| **Check if data matches a distribution** | **Metrics** | [Representativeness](metrics/representativeness.md) | Low (CPU only) |
| **Describe columns as histograms** | **Metrics** | [Distribution](metrics/distribution.md) | Low (CPU only) |
| **Measure category diversity** | **Metrics** | [Diversity](metrics/diversity.md) | Low (CPU only) |
| **Compare train/test distributions** | **Gap** | [Domain Gap](metrics/domain_gap.md) | High (requires PyTorch) |
| **Check image quality** | **Features** | [Image Features](metrics/visual_features.md) | Medium (CPU only) |
| **Generate image embeddings** | **Features** | [Image Embedding](metrics/image_embedding.md) | High (requires PyTorch) |
| **Reduce columns or an embedding with a PCA computed elsewhere** | **Features** | [PCA Encoder](metrics/pca.md) | Low (CPU only) |
| **Compare the vocabulary of text columns** | **Metrics** + **Features** + **Gap** | [Text Tokens Encoder](metrics/text_tokens.md) or [Text Hashing Encoder](metrics/text_hashing.md) + [Domain Gap](metrics/domain_gap.md) | Low (CPU only; the gap uses PyTorch) |
| **Compare the meaning of text columns** | **Features** + **Gap** | [Text Embedding Encoder](metrics/text_embedding.md) + [Domain Gap](metrics/domain_gap.md) | High (requires PyTorch; downloads a model) |
| **Place data on a 2-D t-SNE map for viewing** | **Features** | [t-SNE Encoder](metrics/tsne.md) (map built with openTSNE) | Low to medium (CPU only) |
| **Read angles (headings, directions) without the jump at 360°** | **Features** | [Angle](metrics/angle.md) | Low (CPU only) |
| **Summarize time Series (statistics, derivatives, integral per channel)** | **Features** + **Metrics** | [Series Features](metrics/series_features.md) + any metric | Low (CPU only) |
| **Compare the rhythms of time Series** | **Features** + **Gap** | [Fourier](metrics/fourier.md) + [Domain Gap](metrics/domain_gap.md) | Low (CPU only; the gap uses PyTorch) |

### Complexity Guide

- **Low (CPU only)**: Metrics (Completeness, Representativeness, Diversity) — runs on any machine
- **Medium**: Features (Image Features) — requires opencv, but no GPU needed
- **High (GPU recommended)**: Features (Image Embedding), Gap (Domain Gap) — use PyTorch, faster with GPU

### The Math behind the metrics

Each metric is based on established statistical methods:

**Metrics Interface:**
- **Completeness**: Ratio of non-null values
- **Representativeness**: χ² (Chi-Square), KS (Kolmogorov-Smirnov), Shannon Entropy, GRTE
- **Distribution**: Fixed-range histograms
- **Diversity**: Simpson, Gini-Simpson, Shannon Entropy, Richness

**Gap Interface:**
- **Domain Gap**: MMD (Linear, RBF, Poly), FID, Wasserstein, KLMVN, PAD, CMD

**Features Interface:**
- **Image Features**: Laplacian variance, histogram entropy
- **Image Embedding**: Pre-trained ResNet embeddings
- **PCA Encoder**: Projection on PCA components given inline (mean, components, optional scale and whitening)
- **Text Tokens Encoder**: Per-text token frequencies over the whole vocabulary of a Hugging Face tokenizer
- **Text Hashing Encoder**: scikit-learn `HashingVectorizer`: hashed word or character n-gram counts
- **Text Embedding Encoder**: Sentence embeddings of a pinned pretrained model (sentence-transformers)
- **t-SNE Encoder**: Placement of rows on a pickled openTSNE map (openTSNE `transform`)

## Available Metrics by Interface

### Metrics Interface (`dqm_ml.metrics`)

These are the most commonly used metrics for tabular data quality:

- **[Completeness](metrics/completeness.md)** - Checks for missing/null values in your data
- **[Representativeness](metrics/representativeness.md)** - Validates that data follows an expected distribution (Normal, Uniform, or a reference histogram copied from the Distribution output)
- **[Distribution](metrics/distribution.md)** - Computes per-column histograms on declared ranges, written to the metrics output
- **[Diversity](metrics/diversity.md)** - Measures category diversity via Simpson, Gini-Simpson, Shannon, and Richness indices

Package: `dqm-ml-core` | Entry Point: `dqm_ml.metrics`

### Features Interface (`dqm_ml.features`)

For extracting feature columns from data:

- **[Image Features](metrics/visual_features.md)** - Extracts image quality indicators like brightness, contrast, sharpness, and entropy
- **[Image Embedding](metrics/image_embedding.md)** - Generates vector embeddings from images (ResNet-18 by default) for downstream analysis
- **[PCA Encoder](metrics/pca.md)** - Projects columns or an embedding on principal components given inline
- **[Text Tokens Encoder](metrics/text_tokens.md)** - Turns texts into token frequencies over the vocabulary of a Hugging Face tokenizer
- **[Text Hashing Encoder](metrics/text_hashing.md)** - Turns texts into hashed n-gram counts of a chosen width (scikit-learn `HashingVectorizer`)
- **[Text Embedding Encoder](metrics/text_embedding.md)** - Turns texts into sentence embeddings of a pinned French model, to compare their meaning
- **[t-SNE Encoder](metrics/tsne.md)** - Places the rows of any selection on a t-SNE map built with openTSNE, for viewing
- **[Angle](metrics/angle.md)** - Writes the sine and the cosine of angle columns, so that 359° and 1° are close
- **[Series Features](metrics/series_features.md)** - Summarizes each channel of each time Series Sample: statistics of its values, derivatives and integral
- **[Fourier](metrics/fourier.md)** - Encodes each time Series Sample by the magnitudes of the first Fourier coefficients of its channels, for a Domain Gap

Packages: `dqm-ml-core`, `dqm-ml-images`, `dqm-ml-pytorch`, `dqm-ml-encoders` | Entry Point: `dqm_ml.features`

### Gap Interface (`dqm_ml.gap`)

For pairwise comparison between two Sample Selections:

- **[Domain Gap](metrics/domain_gap.md)** - Measures statistical distance between two datasets (useful for comparing dataset distributions)

Package: `dqm-ml-pytorch` | Entry Point: `dqm_ml.gap`

## How Metrics are Configured

Each metric is configured under its corresponding interface in your YAML config:

- `features:` — Image Features, Image Embedding
- `metrics:` — Completeness, Representativeness, Diversity, Distribution
- `gap:` — Domain Gap

See the [Configuration Guide](configuration/overview.md) for details.

Each metric page has:
- Configuration parameters
- Example YAML config
- Output format
