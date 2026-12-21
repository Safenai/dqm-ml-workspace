### 2.4 Features Processors

Features processors take a **Sample Selection** and compute a **Feature** on each sample. The output is the original data enriched with new columns.

#### Image Features

Computes image quality features (luminosity, contrast, blur, entropy) on image columns.

```yaml
features:
  processors:
    - name: image_quality
      type: image_features
      columns:
        input: ["image_bytes"]
      features: [luminosity, contrast, blur, entropy]   # only these are computed and written
      batch_size: 64               # images decoded at once inside a loader batch (memory only)
      grayscale: true              # kept for compatibility, no effect
      normalize: true
      laplacian_kernel: 3x3        # 3x3 or 5x5
      clip_percentiles: [2, 98]
      luminosity_weights: bt709    # RGB → gray weights (default bt709); bt2020 or a custom list
      histogram:
        bins: 256
```

> See [Image Features](../metrics/visual_features.md) for detailed parameter documentation.

> **💡 Runnable example:** See [../../examples/scenario/visual_features.md](../../examples/scenario/visual_features.md) for this processor in a complete pipeline.

#### Image Embedding

Computes vector embeddings from images using a pretrained model (e.g., ResNet). Embeddings feed into Domain Gap computation.

```yaml
features:
  processors:
    - name: image_embeddings
      type: image_embedding
      columns:
        input: ["image_bytes"]
      model:
        arch: resnet18
        n_layer_feature: -2
        device: auto              # auto (the interface or root compute.device) | cpu | cuda
      infer:
        batch_size: 32
        width: 224
        height: 224
        norm_mean: [0.485, 0.456, 0.406]
        norm_std: [0.229, 0.224, 0.225]
```

> See [Image Embedding](../metrics/image_embedding.md) for architecture selection and normalization guidance.

> **💡 Runnable example:** See [../../examples/scenario/embeddings.md](../../examples/scenario/embeddings.md) for this processor in a complete pipeline.

#### Encoders

An encoder turns its input columns into one vector column, **named after
the processor** (`name`); it rejects `columns.exclude`, `prefix` and
`suffix`. dqm-ml fits nothing: the parameters, map, tokenizer, reference
counts or model are given in the configuration.

| Type | Input | Keys | Output width | Package |
|------|-------|------|--------------|---------|
| `pca` | Columns or vector columns (time Series channels, for example), by name, in the order of the parameters | `encoder` (`mean`, `components`, `scale`, `whiten`, `explained_variance`) | The number of components | `dqm-ml-encoders` |
| `tsne` | Columns or one vector column, by name, in the map's order | `encoder.path`, `transform` | The map's (2 or 3) | `dqm-ml-encoders` |
| `text_tokens` | One text column | `tokenizer`, `mode`, `norm`, `tf`, `document_frequencies` | The tokenizer's vocabulary | `dqm-ml-encoders` |
| `text_hashing` | One text column | `n_features`, `analyzer`, `ngram_range`, `norm`, `alternate_sign`, `lowercase`, `binary` | `n_features` | `dqm-ml-encoders` |
| `text_embedding` | One text column | `model` | The model's (384) | `dqm-ml-pytorch` |
| `fourier` | The channels of a time Series loader, by name or pattern (every channel by default) | `detrend`, `taper`, `values`, `keep.first` | `keep.first` (at most W/2) × the channels | `dqm-ml-encoders` |

#### PCA

Projects the rows of its input on principal components given inline, for
example to shorten a set of columns or an embedding before a Domain Gap. The
parameters are computed elsewhere (typically scikit-learn); dqm-ml fits
nothing. Requires `dqm-ml-encoders`.

```yaml
features:
  processors:
    - name: project_quality                     # also the output column
      type: pca
      columns:
        input: [brightness, contrast, sharpness]   # several scalar columns in order, or vector columns
      encoder:
        mean: [0.50, 0.29, 0.50]                  # required, one value per input value
        scale: [0.22, 0.16, 0.31]                 # optional
        components:                               # one row per output value
          - [0.71, 0.70, 0.05]
          - [-0.10, 0.08, 0.99]
        whiten: false                             # true requires explained_variance
```

> See [PCA Encoder](../metrics/pca.md) for what a projection cannot see, the checks made at startup and how to copy the parameters from scikit-learn.

#### Fourier

On a [time Series](data_selection.md#36-time-series) loader, encodes each
Sample by the magnitudes of the first Fourier coefficients of each channel,
after a constant detrend and a Hann taper: which rhythms the Sample holds,
and how strong. The Embedding, named after the processor, is read by the
Domain Gap; every Sample must have the same width and step. Requires
`dqm-ml-encoders`.

```yaml
features:
  processors:
    - name: spectrum                  # also the output column
      type: fourier
      columns:
        input: [altitude, speed]      # the default: every channel
      detrend: constant               # or none
      taper: hann                     # or none
      values: magnitude               # or log_power
      keep:
        first: 16                     # coefficients per channel, coefficient 0 left out
```

> See [Fourier](../metrics/fourier.md) for why magnitudes, the Hann taper and the detrend, the one-width rule and the use with the Domain Gap.

#### Text Tokens

Turns each text of one string column into token frequencies over the whole
vocabulary of a Hugging Face tokenizer: a built-in name (downloaded once at
a pinned commit) or the path of a `tokenizer.json`. The output column, named
after the processor, has one value per token of the vocabulary.

```yaml
features:
  processors:
    - name: report_tokens
      type: text_tokens
      columns:
        input: [report_text]              # exactly one string column
      tokenizer: bert-base-uncased        # or vocab/my-tokenizer/tokenizer.json
      mode: frequency                     # frequency | sqrt_frequency | counts | log1p | binary | tfidf
      norm: none                          # none | l1 | l2, after the weighting; default l2 for log1p and tfidf
```

`mode: tfidf` weights each token by its rarity in reference texts you count
yourself with the same tokenizer (`document_frequencies`, inline or a JSON
file); `tf` sets the count it multiplies (`counts`, `log1p` or `binary`).
Both keys apply to `tfidf` only.

> See [Text Tokens Encoder](../metrics/text_tokens.md) for what token vectors measure, the built-in tokenizers, the modes and norms, the reference counts of `tfidf` and the memory one batch takes.

#### Text Hashing

Turns each text of one string column into hashed word or character n-gram
counts, with scikit-learn's `HashingVectorizer` (its key names and
defaults). The output column, named after the processor, has `n_features`
values.

```yaml
features:
  processors:
    - name: report_hash
      type: text_hashing
      columns:
        input: [report_text]              # exactly one string column
      n_features: 4096                    # required
      analyzer: word                      # word | char | char_wb
      ngram_range: [1, 2]
      norm: l2                            # l1 | l2 | null
```

> See [Text Hashing Encoder](../metrics/text_hashing.md) for every key, how texts are split into words and the memory one batch takes.

#### Text Embedding

Turns each text of one string column into the sentence embedding of a
pretrained model, run on `compute.device`. Only the models listed in the
encoder's page are accepted; the output column, named after the processor,
has the model's width (384 for `antoinelouis/french-me5-small`).

```yaml
features:
  processors:
    - name: report_meaning
      type: text_embedding
      columns:
        input: [report_text]              # exactly one string column
      model: antoinelouis/french-me5-small
```

> See [Text Embedding Encoder](../metrics/text_embedding.md) for the models, the 512-token limit, the download at first use and the gap metrics that suit the vectors.

#### t-SNE

Places each input row on a t-SNE map you built with openTSNE and saved to a
file, and emits its map coordinates. For viewing: a gap on the coordinates is
not supported. Requires `dqm-ml-encoders`.

```yaml
features:
  processors:
    - name: quality_map                            # also the output column
      type: tsne
      columns:
        input: [brightness, contrast, sharpness]   # the map's columns in order, or one vector column
      encoder:
        path: maps/train_map.pkl                   # openTSNE TSNEEmbedding, saved with pickle or joblib
      transform:                                   # openTSNE's placement settings (defaults shown)
        perplexity: 5
        k: 25
        n_iter: 250
        learning_rate: 0.1
        early_exaggeration_iter: 0
```

> See [t-SNE Encoder](../metrics/tsne.md) for what the map shows, how to build it, scaling, security, the supported openTSNE versions and the checks made at startup.

#### Angle

Writes the sine and the cosine of each angle column, as `<column>_sin` and
`<column>_cos`, so that angles on both sides of 0° (359° and 1°) get close
values. Requires `dqm-ml-encoders`.

```yaml
features:
  processors:
    - name: heading_angle
      type: angle
      columns:
        input: [heading]   # numeric columns, by name or pattern
      unit: degrees        # required: degrees or radians
```

> See [Angle](../metrics/angle.md) for the outputs, the nulls, and how histograms and distances should read the two columns.

#### Series Features

On a [time Series](data_selection.md#36-time-series) loader, summarizes
each channel of each Sample by the mean, standard deviation, min, max and
median of its values, of its first and second derivatives, and of its
cumulative integral: `<channel>_mean`, `<channel>_d1_max`,
`<channel>_int_max`, and so on. Requires `dqm-ml-encoders`.

```yaml
features:
  processors:
    - name: flight_summary
      type: series_features
      features: [statistics, derivatives, integral]   # the default: every group
      columns:
        input: [altitude, speed]                      # the default: every channel
```

> See [Series Features](../metrics/series_features.md) for the formulas, the output names and the checks on short Samples.
