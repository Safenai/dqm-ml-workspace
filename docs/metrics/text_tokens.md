# Text Tokens Encoder

The `text_tokens` encoder turns each text of a column into a vector of
weighted token counts over the **whole vocabulary** of a Hugging Face
tokenizer. The vectors can feed a [Domain Gap](domain_gap.md) processor,
which then compares the **vocabulary** of two text selections. It runs in
one job: no earlier run. Only `mode: tfidf` reads reference counts, which
you compute once (see [Reference counts of `tfidf`](#reference-counts-of-tfidf)).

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
  counts. Topical words are rarer and weigh less in a distance, unless
  `tfidf` weights them up.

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
      mode: frequency                       # frequency | sqrt_frequency | counts | log1p | binary | tfidf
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
| `norm` | string | `l2` for `log1p` and `tfidf`, `none` otherwise | `none`, `l1` or `l2`: each weighted vector divided by its norm (below) |
| `tf` | string | `counts` | `tfidf` only: `counts`, `log1p` or `binary`, the count multiplied by idf |
| `document_frequencies` | mapping | — (required with `tfidf`) | `tfidf` only: the reference counts, inline (`texts`, `tokens`) or a JSON file (`path`) (below) |

`tf` or `document_frequencies` with another mode stops the job at startup.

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

### The modes

With c the counts of one text over the V tokens:

| `mode` | Value | When to use |
|--------|-------|-------------|
| `frequency` (default) | c / Σc: each token's share of the text; a row sums to 1 | Compare what texts are made of, whatever their length |
| `sqrt_frequency` | √(c / Σc) | Same, with less weight on the very frequent tokens. The Euclidean distance between two such vectors is (√2 times) the Hellinger distance between the two token distributions |
| `counts` | c | Length matters to you: a longer text has a larger vector, so a gap mixes "texts got longer" with "texts use other words" |
| `log1p` | ln(1 + c): a token used 10 times weighs 2.4, not 10 | Texts where a word is repeated a lot (lists, logs, templates) |
| `binary` | 1 where c > 0, else 0: is the token used at all? | Short, keyword-like texts; repetition ignored. Longer texts still use more distinct tokens |
| `tfidf` | tf × idf, with idf = ln((1 + N) / (1 + df)) + 1 | Topic shift: tokens used in few reference texts weigh more than tokens used everywhere |

`log1p` is ln(1 + c), so a token used once weighs 0.69. It is not
scikit-learn's `sublinear_tf`, which gives 1 + ln(c) (a token used once
weighs 1).

### The norm

`norm` divides each weighted vector by its length, after the weighting:

| `norm` | Each vector divided by | Default for |
|--------|------------------------|-------------|
| `none` | nothing | `frequency`, `sqrt_frequency`, `counts`, `binary` |
| `l1` | the sum of its absolute values: a row sums to 1 | — |
| `l2` | its Euclidean length: a row has length 1 | `log1p`, `tfidf` |

A norm removes the length of the text from the vector, so a gap sees which
tokens are used, not how many. `frequency` is already `counts` with `l1`,
and `sqrt_frequency` already has length 1: their default `none` keeps their
values. With a norm, `binary` vectors are no longer 0 and 1.

### `tfidf`

`tfidf` multiplies, for each token, a count of the text (tf) by the
token's rarity in reference texts (idf):

- **tf** (`tf`): `counts` (c, the default), `log1p` (ln(1 + c)) or `binary`
  (1 where c > 0);
- **idf**: ln((1 + N) / (1 + df)) + 1, where N is the number of reference
  texts and df the number of them containing the token. A token in every
  reference text has idf 1; a token in none has the largest idf,
  ln(1 + N) + 1. This is scikit-learn's default (smoothed) idf.

The order is: counts, tf, × idf, then the norm (`l2` by default). With
`tf: counts` and `norm: l2`, `frequency` instead of `counts` would give the
same vector, so `tf` has no `frequency`.

The idf is fixed by the reference counts you give: data compared later does
not change it, so vectors of different runs stay comparable.

### Reference counts of `tfidf`

dqm-ml fits nothing: you count the reference texts once, with the same
tokenizer, and give the counts in `document_frequencies`. Tokens are
identified by their **id** in the tokenizer, the position of their value in
the vector. Inline:

```yaml
      mode: tfidf
      tf: counts                            # counts | log1p | binary
      norm: l2                              # the default for tfidf
      document_frequencies:
        texts: 1000                         # N, the number of reference texts (> 0)
        tokens: {1996: 1000, 4937: 12}      # token id -> number of reference texts containing it
```

or as a JSON file holding the same two keys (ids as strings, as JSON keys
are):

```yaml
      document_frequencies:
        path: reference/report_tokens_df.json
```

```json
{"texts": 1000, "tokens": {"1996": 1000, "4937": 12}}
```

A token id left out has df 0. At startup, the job stops when `texts` is not
above 0, a df is negative or above `texts`, a token id is outside the
tokenizer's vocabulary, the file cannot be read, or `path` is given with
`texts` or `tokens`.

These lines count the reference texts as the encoder does (no special
tokens, no truncation) and write the file, here for `bert-base-uncased`
at the commit dqm-ml pins (for your own `tokenizer.json`, use
`Tokenizer.from_file(path)`):

```python
import json
from collections import Counter

from tokenizers import Tokenizer

tokenizer = Tokenizer.from_pretrained(
    "google-bert/bert-base-uncased", revision="86b5e0934494bd15c9632b12f734a8a67f723594"
)
tokenizer.no_truncation()
tokenizer.no_padding()

reference_texts = ["the cat sat on the mat", "a dog ran"]  # your reference texts
df = Counter()
for encoding in tokenizer.encode_batch(reference_texts, add_special_tokens=False):
    df.update(set(encoding.ids))
with open("report_tokens_df.json", "w", encoding="utf-8") as file:
    json.dump({"texts": len(reference_texts), "tokens": {str(i): n for i, n in df.items()}}, file)
```

Every token id of the vocabulary has its own value in the vector: there is
no bucket of rare tokens, so each token gets its own idf.

### Empty texts

A text without tokens (empty, or whitespace only) gives a **zero vector**,
in every mode and with every norm. Texts are never null: a null stops the run at the first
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
