# Text Hashing Encoder

The `text_hashing` encoder turns each text of a column into a vector of
hashed word (or character) n-gram counts, of a width you choose. It is
exactly scikit-learn's
[`HashingVectorizer`](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.HashingVectorizer.html):
nothing is fitted and nothing is downloaded, so the same text always gives
the same vector. The vectors can feed a [Domain Gap](domain_gap.md)
processor, which then compares the **vocabulary** of two text selections.

Like [`text_tokens`](text_tokens.md), it is lexical: meaning and word order
are invisible. Unlike it, the width does not depend on a tokenizer's
vocabulary, and words never seen before still get their own (hashed)
columns.

## Processor Information

- **Class**: `TextHashingProcessor`
- **Package**: `dqm-ml-encoders`
- **Type Name**: `text_hashing`

## Configuration

```yaml
features:
  processors:
    - name: report_hash
      type: text_hashing
      columns:
        input: [report_text]                # exactly one string column, written by name
      n_features: 4096                      # required: the width of the vector
      analyzer: word                        # word | char | char_wb
      ngram_range: [1, 2]                   # words and pairs of words
gap:
  processors:
    - name: text_gap
      type: domain_gap
      columns: {input: [report_hash]}
      distance: {metric: mmd_linear}
```

The keys are scikit-learn's, with scikit-learn's defaults (but
`n_features`, which you must set):

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `columns.input` | list[string] | — (required) | Exactly one string column, written by name (no pattern, no `exclude`) |
| `n_features` | int > 0 | — (required) | Number of columns of the output vector |
| `analyzer` | string | `word` | `word`: word n-grams; `char`: character n-grams; `char_wb`: character n-grams inside word boundaries (padded with a space) |
| `ngram_range` | [int, int] | `[1, 1]` | Lower and upper bound of the n-gram lengths, 1 ≤ min ≤ max |
| `norm` | `l1`, `l2` or `null` | `l2` | Norm each row is divided by; `null` keeps the counts |
| `alternate_sign` | bool | `true` | A hash-dependent sign on each n-gram, so that collisions tend to cancel instead of adding up |
| `lowercase` | bool | `true` | Lowercase the texts before splitting them |
| `binary` | bool | `false` | Count an n-gram once per text, whatever its occurrences (before the norm) |

### Word splitting

With `analyzer: word`, scikit-learn's default pattern keeps the words of
**two or more** letters, digits or underscores: punctuation splits words,
and one-character words (`a`, `I`, `x`) are dropped. Accents are kept.

### Choosing `n_features`

`n_features` has no default: the width is a cost you choose. Distinct
n-grams that hash to the same column add up (or cancel, with
`alternate_sign`); a larger width gives fewer collisions. Powers of 2
(`1024`, `4096`, `2**20` in scikit-learn's default) are a convention only:
any positive integer works.

## Output

| Column | Type | Description |
|--------|------|-------------|
| `<name>` (the processor name) | fixed-size list of float32, width `n_features` | The hashed n-gram counts, normalised by `norm` |

A text without n-grams (empty, whitespace only, or only one-character words
with `analyzer: word`) gives a **zero vector**. Texts are never null: a null
stops the run at the first batch, naming the row; fill or filter nulls
upstream. The vector does not depend on how the data is split into batches
or selections.

## Memory

Each row holds `n_features` float32 values: one batch takes `n_features` ×
`batch_size` × 4 bytes in the output (4096 × 10,000 rows ≈ 0.16 GB), and the
features output and the gap's buffers hold the same width per row. The
encoder computes a batch in chunks of at most 64 MB.

## Not exposed in this release

These `HashingVectorizer` settings keep scikit-learn's defaults:
`token_pattern`, `strip_accents`, `stop_words`, `preprocessor`, `tokenizer`,
`input`, `encoding`, `decode_error` and `dtype` (the output is always
float32).

## Gap metrics on hashed vectors

Hashed vectors are sparse like token vectors; the advice of
[gap metrics on token vectors](text_tokens.md#gap-metrics-on-token-vectors)
applies. With `alternate_sign: true` the values can be negative.

## Related

- [Text Tokens Encoder](text_tokens.md) — token frequencies over a tokenizer's vocabulary
- [Text Embedding Encoder](text_embedding.md) — sentence embeddings, to compare meaning rather than words
- [Domain Gap](domain_gap.md) — measuring the gap on the vectors
- [Width and cost of the gap metrics](domain_gap.md#width-and-cost) — how the output width drives the time and memory of each gap
- [Features configuration: text hashing](../configuration/features.md#text-hashing-encoder)
