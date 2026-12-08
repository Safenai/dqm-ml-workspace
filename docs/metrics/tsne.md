# t-SNE Encoder

The `tsne` encoder places each row of its input on a **t-SNE map** that you
built with [openTSNE](https://opentsne.readthedocs.io/) and saved to a file,
and emits its 2-D or 3-D map coordinates as a vector column. Every selection
lands on the same map, so a visual tool (DebiAI, a notebook) can show where
new data falls among the data the map was built on. dqm-ml builds no map.

## Read this first: what the map shows

t-SNE keeps **local neighborhoods**: rows that are close in the input
stay close on the map. It does not keep anything else:

- **Distances between clusters mean nothing.** Two clusters far apart on the
  map are not necessarily far apart in the input, and the reverse.
- **Cluster sizes mean nothing.** t-SNE expands dense regions and shrinks
  sparse ones.
- **Empty space means nothing.** A gap between two groups of points is an
  effect of the layout, not a measured distance.

| Use | Status | Why |
|-----|--------|-----|
| **Viewing** where selections fall, and which map rows a new row sits among | Sound: the main use | This is what t-SNE keeps |
| **A domain gap on the map coordinates** | Possible in specific cases, still to be defined | The map distorts distances non-uniformly, so a gap on it is not a gap on the input. Measure the gap on the input (or a [PCA projection](pca.md)) by default |
| **Clustering on the map** | Risky | Clusters on a t-SNE map depend on the perplexity and can appear in data without structure; cluster the input instead |

**Rows are placed one by one.** Each row is positioned against the fixed map,
without interaction with the other rows (openTSNE's `transform`). The
placement is approximate: a row lands near the map rows it is closest to. A
group of rows unlike any map row still lands at the edge of the closest
region; it does not form a cluster of its own.

## Processor Information

- **Class**: `TsneEncoderProcessor`
- **Package**: `dqm-ml-encoders` (install with `pip install "dqm-ml[encoders]"`)
- **Type Name**: `tsne`

## Configuration

```yaml
features:
  processors:
    - name: quality_map                            # also the output column
      type: tsne
      columns:
        input: [brightness, contrast, sharpness]   # several numeric columns, in the map's order
      encoder:
        path: maps/train_map.pkl                   # openTSNE TSNEEmbedding, saved with pickle or joblib
      transform: {perplexity: 5, k: 25, n_iter: 250}   # optional; openTSNE's defaults
```

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `columns.input` | list[string] | — (required) | Several scalar numeric columns, in the order of the columns the map was built on, or one fixed-size vector column; by name (no wildcard) |
| `encoder.path` | string | — (required) | The map: an `openTSNE.TSNEEmbedding` saved with `pickle` or `joblib`; a local path |
| `transform.perplexity` | float | `5` | Neighbors of each placed row among the map rows |
| `transform.k` | int | `25` | Map neighbors used for the starting position |
| `transform.n_iter` | int | `250` | Optimization iterations of the placement |
| `transform.learning_rate` | float | `0.1` | Gradient-descent step of the placement |
| `transform.early_exaggeration_iter` | int | `0` | Iterations with exaggerated attraction |

The `transform` settings are the arguments of openTSNE's
`TSNEEmbedding.transform`, with its defaults; they are not stored in the
map. The settings used to build the map (perplexity, metric, neighbor
method) are inside the file.

## The map: built by you

```python
from openTSNE import TSNE
import joblib

embedding = TSNE(perplexity=30, random_state=0).fit(X_reference)
joblib.dump(embedding, "maps/train_map.pkl")
```

`X_reference` has one row per sample and one column per input value, in the
order of `columns.input`. Keep the original map coordinates
(`np.asarray(embedding)`) for your own plots: they stay in the file.

## Input

- **Several scalar columns:** each row is the vector of their values, in the
  order of `columns.input`. The columns and their order must be the ones
  the map was built on; dqm-ml checks the count, not the order.
- **One vector column** (fixed-size list, for example an embedding): its
  width must be the map's. A vector column must be the only input.

### Scaling

The data in the loader must be prepared exactly like the data the map was
built on. A mismatch runs without error but places every row wrongly. Here
"scaled" means with the scaler the map was built on:

| Map built on | Data in the loader | Result |
|---|---|---|
| unscaled | unscaled | correct |
| unscaled | scaled | wrong |
| scaled | unscaled | wrong |
| scaled | scaled | correct |

There is no `mean` or `scale` key. For columns computed during the job (for
example `brightness` from the image features), put the [`pca`
encoder](pca.md) first (it has `mean` and `scale`) and build the map on its
output, the usual PCA then t-SNE recipe; or build the map on unscaled
values.

## Output

| Column | Type | Description |
|--------|------|-------------|
| `<name>` (the processor name) | `FixedSizeList<float32>[dims]` | Map coordinates of each row (`dims`: the map's, 2 or 3) |

To plot it, split it into x and y (and z) in the viewing tool.

**Every row is placed with `transform`**, the rows used to build the map
included: they land close to, not at, their original position. Two
selections are therefore placed the same way. The coordinates do not depend
on the batch size: each row is placed on its own.

## Nulls

A null, NaN or infinite value in an input column stops the job at the batch
that holds it. The message names the column, the first row and the number of
rows affected, and says to fill or filter the data before dqm-ml.

## Checks

| Checked | When |
|---------|------|
| The file loads and holds an `openTSNE.TSNEEmbedding` (else the error gives the installed openTSNE version) | Startup |
| The map's neighbor index exposes its rows (`annoy` or `exact` neighbors) | Startup |
| With several input columns: their count equals the map's width | Startup |
| The input names columns (no wildcard), and they exist | Startup, then the first batch |
| A vector input's width equals the map's | First batch |
| No null, NaN or infinite value in the input | Every batch |
| **Not checked**: the order, units and scaling of the columns | — |

## Security

Loading a pickle runs code. Load only maps you built or trust. The `path` is
always written in the configuration; dqm-ml never looks for a map on its own.

## openTSNE versions

A pickle is not a file format: it stores openTSNE's class names and internal
attributes, which the installed openTSNE must still understand, and it does
not record the openTSNE version that wrote it. Build maps with the same
openTSNE version as dqm-ml when you can.

An `exact` map also stores a scikit-learn object (its neighbor index), so it
loads only with the scikit-learn version that built it. Build `exact` maps
with the scikit-learn installed alongside dqm-ml, or use `annoy`, which does
not depend on scikit-learn.

| Map built with | Neighbors | numpy | Loads with dqm-ml's openTSNE |
|---|---|---|---|
| openTSNE 1.0.0 to 1.0.4 | `annoy` | 1.26 or 2 | yes (tested 2026-12-07) |
| openTSNE 1.0.0 to 1.0.4 | `exact` | 1.26 or 2 | yes, with the same scikit-learn version as the one that built the map |
| any | `hnswlib` | — | not tested: rebuild with `annoy` or `exact` |
| openTSNE 0.x | — | — | not supported |

## Related

- [PCA encoder](pca.md) — reducing or scaling the input first
- [Domain Gap](domain_gap.md)
- [Features configuration: tsne](../configuration/features.md#t-sne-encoder)
