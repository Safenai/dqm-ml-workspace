# DQM-ML Encoders

Encoders for DQM-ML V2: features processors that turn columns or texts into
vectors, for a [Domain Gap](https://irt-systemx.github.io/dqm-ml/metrics/domain_gap/)
or for viewing. dqm-ml fits nothing: the PCA parameters, the t-SNE map and
the tokenizer come from you, so that every run is compared in the same space.

## Installation

```bash
pip install "dqm-ml[encoders]"   # through the metapackage
pip install dqm-ml-encoders      # the package alone
```

| Install | Enables | Installs | Downloads at first use |
|---|---|---|---|
| `dqm-ml[encoders]` | `pca`, `tsne`, `text_tokens`, `text_hashing` | openTSNE, scikit-learn, the Hugging Face `tokenizers` library | the built-in tokenizer used: bert-base-uncased, bert-base-multilingual-cased or camembert-base (0.5–2 MB, the `tokenizer.json` only) |

The package has no extras and does not install PyTorch. openTSNE has no
Linux aarch64 wheel: there, the install builds it from source and needs a
C/C++ compiler.

> **Note:** `dqm-ml-encoders` provides processors only — no CLI or job
> orchestration. Use it directly from Python, or with `dqm-ml-job` for YAML
> configurations.

## Processors

All are features processors, registered under the `dqm_ml.features`
entry-point group. Each writes one column named after the processor.

| Type | Class | What it does |
|------|-------|--------------|
| `pca` | `PcaEncoderProcessor` | Projects columns or an embedding on principal components given inline (`encoder: {mean, components}`, optional scale and whitening) |
| `tsne` | `TsneEncoderProcessor` | Places each row on a t-SNE map you built and pickled with openTSNE (`encoder: {path}`), for viewing |
| `text_tokens` | `TextTokensProcessor` | Counts the tokens of one text column over the whole vocabulary of a Hugging Face tokenizer (built-in name or `tokenizer.json` path) |
| `text_hashing` | `TextHashingProcessor` | Hashes the word or character n-grams of one text column into `n_features` values (scikit-learn `HashingVectorizer`) |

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

See the [PCA](https://irt-systemx.github.io/dqm-ml/metrics/pca/),
[t-SNE](https://irt-systemx.github.io/dqm-ml/metrics/tsne/),
[Text Tokens](https://irt-systemx.github.io/dqm-ml/metrics/text_tokens/) and
[Text Hashing](https://irt-systemx.github.io/dqm-ml/metrics/text_hashing/)
encoder pages for every key. Sentence embeddings of texts
(`text_embedding`) need PyTorch: they are in `dqm-ml-pytorch`.
