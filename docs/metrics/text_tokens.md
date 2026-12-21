# Text Tokens Encoder

The `text_tokens` encoder turns each text of a column into a vector of token
frequencies over the **whole vocabulary** of a Hugging Face tokenizer. The
vectors can feed a [Domain Gap](domain_gap.md) processor, which then
compares the **vocabulary** of two text selections. It runs in one job: no
earlier run and no reference file.

## Read this first: lexical, not semantic

A token vector keeps which tokens a text uses and how often. It drops
everything else:

- **Meaning is invisible.** Synonyms, paraphrases and translations are
  different tokens. A change of meaning with the same words gives no gap;
  the same meaning with other words gives one.
- **Word order is invisible.** "not good" and "good, not" give the same
  vector.
- **Tokens are subword pieces.** With a WordPiece or BPE tokenizer, a rare
  word splits into pieces (`unbelievably` → `un`, `##bel`, `##ie`, `##va`,
  `##bly`). A new word shows up as unusual pieces rather than as an unknown
  token.
- **Frequent tokens dominate.** Punctuation and stopwords carry most of the
  counts. Topical words are rarer and weigh less in a distance.

Token counts are a cheap and readable signal: they show *that* the
vocabulary moved. They do not replace a semantic comparison.

## Processor Information

- **Class**: `TextTokensProcessor`
- **Package**: `dqm-ml-encoders`
- **Type Name**: `text_tokens`

## Configuration

```yaml
features:
  processors:
    - name: report_tokens
      type: text_tokens
      columns:
        input: [report_text]                # exactly one string column, written by name
      tokenizer: bert-base-uncased          # a built-in name, or the path of a tokenizer.json
      mode: frequency                       # frequency | sqrt_frequency | counts
gap:
  processors:
    - name: text_gap
      type: domain_gap
      columns: {input: [report_tokens]}
      distance: {metric: mmd_linear}
```

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `columns.input` | list[string] | — (required) | Exactly one string column, written by name (no pattern, no `exclude`) |
| `tokenizer` | string | — (required) | A built-in tokenizer name (below), or the local path of a `tokenizer.json` |
| `mode` | string | `frequency` | Weighting of the counts (below) |

## Tokenizers

### Built-in tokenizers

A built-in name downloads the `tokenizer.json` of a Hugging Face repository
at a pinned commit, on first use, into the Hugging Face cache
(`HF_HOME`, `~/.cache/huggingface` by default). Later runs read the cached
file. The pinned commit means the file, and so the vectors, never change.

| Name | Repository | Pinned commit | Vocabulary | Use for |
|------|------------|---------------|------------|---------|
| `bert-base-uncased` | `google-bert/bert-base-uncased` | `86b5e0934494bd15c9632b12f734a8a67f723594` | 30,522 | English text, case ignored |
| `bert-base-multilingual-cased` | `google-bert/bert-base-multilingual-cased` | `3f076fdb1ab68d5b2880cb87a0886f315b8146f8` | 119,547 | Many languages, case kept; wide vectors (see [Memory](#memory)) |
| `camembert-base` | `almanach/camembert-base` | `a75967561c78f2aa81cc41045378d3b4ee25af9e` | 32,005 | French text |

When the download fails (no network, proxy), the job stops at startup,
naming the repository and the commit. On a machine without network, use a
path instead, or a pre-filled cache (see [Running without network](../offline.md)).

### Your own `tokenizer.json`

Any other value is read as the local path of a `tokenizer.json` file. Pick
a tokenizer trained on the language and domain of your texts, and check the
license of the model you take it from. To copy a file from the Hugging Face
Hub, at a fixed commit so that it never changes:

```bash
mkdir -p vocab/bert-base-uncased
curl -L -o vocab/bert-base-uncased/tokenizer.json \
  https://huggingface.co/google-bert/bert-base-uncased/resolve/86b5e0934494bd15c9632b12f734a8a67f723594/tokenizer.json
```

A value that is neither a built-in name nor an existing file stops the job
at startup, listing the built-in names.

### What the encoder does with the tokenizer

- **Normalization comes from the tokenizer.** Lowercasing, accent stripping
  and splitting are part of the `tokenizer.json`. There is no `lowercase`
  option.
- **Special tokens are never added.** dqm-ml switches off the truncation and
  padding stored in the file and does not add `[CLS]` or `[SEP]`: the counts
  reflect the text, not a model's input format, and a long text is counted
  whole. A special token written literally in a text (`"[CLS] the cat"`) is
  counted like any token.

## Output

| Column | Type | Description |
|--------|------|-------------|
| `<name>` (the processor name) | fixed-size list of float32, width V | The weighted counts over the tokenizer's vocabulary, in token-id order; computed in float64 |

V is the tokenizer's vocabulary size, added tokens included (30,522 for
`bert-base-uncased`). The vector does not depend on how the data is split
into batches or selections.

### The three modes

With c the counts of one text over the V tokens:

| `mode` | Value | When to use |
|--------|-------|-------------|
| `frequency` (default) | c / Σc: each token's share of the text; a row sums to 1 | Compare what texts are made of, whatever their length |
| `sqrt_frequency` | √(c / Σc) | Same, with less weight on the very frequent tokens. The Euclidean distance between two such vectors is (√2 times) the Hellinger distance between the two token distributions |
| `counts` | c | Length matters to you: a longer text has a larger vector, so a gap mixes "texts got longer" with "texts use other words" |

### Empty texts

A text without tokens (empty, or whitespace only) gives a **zero vector**,
in every mode. Texts are never null: a null stops the run at the first
batch, naming the row; fill or filter nulls upstream.

Zero vectors form a cluster at the origin. When two selections hold
different shares of empty texts, `mmd_linear` and `cmd` move for that reason
alone: filter empty texts out before comparing.

## Memory

The vectors are as wide as the vocabulary. One batch takes about

> V × `batch_size` × 12 bytes

(the float32 output and a float64 copy while it is computed). The features
output and the gap's buffers hold the same width per row.

| `batch_size` | V = 30,522 (`bert-base-uncased`) | V = 119,547 (`bert-base-multilingual-cased`) |
|--------------|----------------------------------|----------------------------------------------|
| 100 | 0.04 GB | 0.14 GB |
| 1,000 | 0.37 GB | 1.4 GB |
| 10,000 (the dataloader default) | 3.7 GB | 14 GB |

When a batch does not fit:

- set a smaller `batch_size` on the dataloader;
- use [`text_hashing`](text_hashing.md), whose width you choose, instead
  of a vocabulary-wide vector.

### The info line

Before the first batch, the encoder logs the memory one batch takes, at the
largest `batch_size` of the dataloaders:

```text
text_tokens report_tokens: 30522 columns x batch 10000 ~ 3.7 GB per batch (float32 output and float64 copy)
```

## Gap metrics on token vectors

Token vectors are sparse, non-negative and dominated by a few frequent
tokens. Not every gap metric suits them:

| Metric | On token vectors |
|--------|------------------|
| `mmd_linear` | Usable: the squared distance between the mean token distributions. Driven by the frequent tokens |
| `mmd_rbf` | Usable; the kernel width `gamma` matters, as on any embedding |
| `pad` | Usable: a classifier that tells the selections apart |
| `cmd` | Usable; grows with the width, so compare it only with the same tokenizer |
| `fid`, `klmvn_diag` | **Not suited**: they model the vectors as Gaussian, which counts are not; and the width makes them slow |

## Things to keep in mind

- **Threads.** The tokenizer encodes each batch on several threads. When a
  job forks processes after the tokenizer is loaded, the `tokenizers`
  library warns about it; set `TOKENIZERS_PARALLELISM=false` in the
  environment to silence it. dqm-ml does not set it.
- **Same tokenizer, same columns.** Vectors from two tokenizers have
  different widths and meanings: compare selections encoded with the same
  `tokenizer`.

## Related

- [Domain Gap](domain_gap.md) — measuring the gap on the vectors
- [Width and cost of the gap metrics](domain_gap.md#width-and-cost) — how the output width drives the time and memory of each gap
- [Features configuration: text tokens](../configuration/features.md#text-tokens-encoder)
