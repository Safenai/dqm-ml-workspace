# DQM-ML Encoders

Encoders for DQM-ML V2: features processors that turn columns or texts into
vectors, for a [Domain Gap](https://safenai.github.io/dqm-ml-workspace/metrics/domain_gap.html)
or for viewing. dqm-ml fits nothing: the PCA parameters, the t-SNE map and
the tokenizer come from you, so that every run is compared in the same space.

## Installation

```bash
pip install "dqm-ml[encoders]"   # through the metapackage
pip install dqm-ml-encoders      # the package alone
```

| Install | Enables | Installs | Downloads at first use |
|---|---|---|---|
| `dqm-ml[encoders]` | `pca`, `tsne`, `text_tokens`, `text_hashing`, `fourier`, `angle`, `series_features` | openTSNE, scikit-learn, the Hugging Face `tokenizers` library | the built-in tokenizer used: bert-base-uncased, bert-base-multilingual-cased or camembert-base (0.5–2 MB, the `tokenizer.json` only) |

The package has no extras and does not install PyTorch. openTSNE has no
Linux aarch64 wheel: there, the install builds it from source and needs a
C/C++ compiler.

> **Note:** `dqm-ml-encoders` provides processors only — no CLI or job
> orchestration. Use it directly from Python, or with `dqm-ml-job` for YAML
> configurations.

## Processors

All are features processors, registered under the `dqm_ml.features`
entry-point group. Each encoder writes one column named after the
processor; `angle` writes two columns per input column, `series_features`
five per channel and summarized signal.

| Type | Class | What it does |
|------|-------|--------------|
| `pca` | `PcaEncoderProcessor` | Projects columns or an embedding on principal components given inline (`encoder: {mean, components}`, optional scale and whitening) |
| `tsne` | `TsneEncoderProcessor` | Places each row on a t-SNE map you built and pickled with openTSNE (`encoder: {path}`), for viewing |
| `text_tokens` | `TextTokensProcessor` | Counts the tokens of one text column over the whole vocabulary of a Hugging Face tokenizer (built-in name or `tokenizer.json` path) |
| `text_hashing` | `TextHashingProcessor` | Hashes the word or character n-grams of one text column into `n_features` values (scikit-learn `HashingVectorizer`) |
| `fourier` | `FourierProcessor` | Encodes each time Series Sample by the magnitudes of the first Fourier coefficients of its channels (constant detrend, Hann taper), for a Domain Gap between the rhythms of two datasets |
| `angle` | `AngleProcessor` | Writes the sine and the cosine of angle columns in degrees or radians (`<column>_sin`, `<column>_cos`), so that 359° and 1° are close |
| `series_features` | `SeriesFeaturesProcessor` | Summarizes each channel of each time Series Sample: mean, std, min, max and median of its values, of its first and second derivatives and of its cumulative integral |

## Example

Project an embedding on two inline components, then measure the gap on the
projection:

```yaml
features:
  processors:
    - name: project
      type: pca
      columns: {input: [emb]}
      encoder:
        mean: [0.0, 0.0, 0.0]
        components: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
gap:
  outputs: {path: gap.parquet}
  processors:
    - {name: gap, type: domain_gap, columns: {input: [project]}, distance: {metric: mmd_linear}}
```

See the [PCA](https://safenai.github.io/dqm-ml-workspace/metrics/pca.html),
[t-SNE](https://safenai.github.io/dqm-ml-workspace/metrics/tsne.html),
[Text Tokens](https://safenai.github.io/dqm-ml-workspace/metrics/text_tokens.html),
[Text Hashing](https://safenai.github.io/dqm-ml-workspace/metrics/text_hashing.html) and
[Fourier](https://safenai.github.io/dqm-ml-workspace/metrics/fourier.html)
encoder pages and the [Angle](https://safenai.github.io/dqm-ml-workspace/metrics/angle.html)
and [Series Features](https://safenai.github.io/dqm-ml-workspace/metrics/series_features.html)
pages for every key. Sentence embeddings of texts
(`text_embedding`) need PyTorch: they are in `dqm-ml-pytorch`.
