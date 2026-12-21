# Text Embedding Encoder

The `text_embedding` encoder turns each text of a column into the sentence
embedding of a pretrained model: texts with close **meanings** get close
vectors, even with other words. The vectors can feed a
[Domain Gap](domain_gap.md) processor, which then compares the meaning of
two text selections, where [`text_tokens`](text_tokens.md) and
[`text_hashing`](text_hashing.md) compare their vocabulary.

## Processor Information

- **Class**: `TextEmbeddingProcessor`
- **Package**: `dqm-ml-pytorch` (with `sentence-transformers`)
- **Type Name**: `text_embedding`

## Configuration

```yaml
features:
  processors:
    - name: report_meaning
      type: text_embedding
      columns:
        input: [report_text]                  # exactly one string column, written by name
      model: antoinelouis/french-me5-small    # the only model of this release
gap:
  processors:
    - name: meaning_gap
      type: domain_gap
      columns: {input: [report_meaning]}
      distance: {metric: mmd_rbf}
```

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `columns.input` | list[string] | — (required) | Exactly one string column, written by name (no pattern, no `exclude`) |
| `model` | string | — (required) | A model of the table below |

There is no `revision`, `prompt`, `dims`, `dtype` or `device` key: dqm-ml
fixes them per model, so that the same model name always gives the same
vectors. The device is the job's (below).

## Models

| Model | Pinned commit | Prompt | Width | License | Language |
|-------|---------------|--------|-------|---------|----------|
| [`antoinelouis/french-me5-small`](https://huggingface.co/antoinelouis/french-me5-small) | `1605fe3b64cb22dde93f30e8fbfb1889742d2753` | `"query: "` | 384 | MIT | French |

Any other name, and any path, stops the job at startup with the list of
models.

- **Download at first use.** The model (about 144 MB) is downloaded from
  the Hugging Face Hub at its pinned commit the first time a job uses it,
  into the Hugging Face cache (`HF_HOME`, `~/.cache/huggingface` by
  default); later runs read the cache. Without network access, the first
  run fails at the first batch: see [Running without network](../offline.md)
  to use a pre-filled cache.
- **The prompt.** The model was trained with a `"query: "` or
  `"passage: "` prefix; dqm-ml always adds `"query: "` before each text.

## Output

| Column | Type | Description |
|--------|------|-------------|
| `<name>` (the processor name) | fixed-size list of float32, width 384 | The sentence embedding, of length (norm) 1 |

The vectors are float32 and normalised by the model (length 1), so their
values are small: about ±0.05 on average, rarely beyond ±0.15. An empty text
gets a vector (the embedding of the prompt alone). Texts are never null: a
null stops the run at the first batch, naming the row.

### Long texts

The model reads at most **512 tokens** per text: longer texts are truncated
by the library, and the end of the text is ignored. See
sentence-transformers' [computing embeddings](https://sbert.net/examples/sentence_transformer/applications/computing-embeddings/README.html)
(`max_seq_length`) and the
[multilingual-e5 model card](https://huggingface.co/intfloat/multilingual-e5-small)
("Long texts will be truncated to at most 512 tokens"). Split long documents
upstream if their end matters.

## Device

The model runs on `compute.device`, or `features.compute.device` when set:

| Setting | Behavior |
|---------|----------|
| `"auto"` | Use the CUDA GPU if available, else the CPU |
| `"cpu"` | Force the CPU |
| `"cuda"` | Force the GPU; without one the run fails when the model loads, at the first batch |

The device changes the speed; the vectors are the same up to float
rounding.

## Gap metrics on text embeddings

| Metric | On text embeddings |
|--------|--------------------|
| `mmd_rbf` | Usable: the usual choice for sentence embeddings |
| `mmd_linear` | Usable: the distance between the mean embeddings |
| `pad` | Usable: a classifier that tells the selections apart |
| `fid`, `klmvn_diag` | Usable; they model the vectors as Gaussian |
| `cmd` | Flattened: its moments of values around ±0.05 stay tiny, so differences are hard to read |
| `wasserstein_1d` | Set `summary.histogram.range` to the values (for example `[-0.2, 0.2]`): the default range spreads them over a few bins |

## Related

- [Text Tokens Encoder](text_tokens.md) and [Text Hashing Encoder](text_hashing.md) — lexical vectors
- [Domain Gap](domain_gap.md) — measuring the gap on the vectors
- [Width and cost of the gap metrics](domain_gap.md#width-and-cost) — how the output width drives the time and memory of each gap
- [Features configuration: text embedding](../configuration/features.md#text-embedding-encoder)
