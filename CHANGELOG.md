# Changelog

## 2.1.1 — Time series, better practices

### Added

* **Added:** A `{column, min, max}` entry of the `distribution` processor's `histogram.ranges` can set its own `bins` (for example `{column: width, min: 0, max: 4096, bins: 64}`), so columns of one processor no longer share one number of bins; the other `min`/`max` entries keep `histogram.bins` as their default. `bins` next to `edges` in one entry stops the job at startup, and `histogram.bins` is refused when no entry reads it (every entry gives `edges` or its own `bins`). Existing configurations are unchanged and give the same histograms.
* **Added:** A documentation page, *Running without network*, for machines that cannot reach the internet: it lists the models DQM-ML downloads at first use (the built-in `text_tokens` tokenizers and the `text_embedding` model from the Hugging Face Hub at their pinned commits, the image Embedding weights from torchvision) and their caches (`HF_HOME`, `TORCH_HOME`), gives the commands that fill both caches on a connected machine, and runs DQM-ML from a copy with `HF_HUB_OFFLINE=1`. The configuration does not change. Nothing changes in the code.
* **Added:** `text_tokens` has three new `mode` values: `log1p` (ln(1 + count), repetition damped), `binary` (1 when the token is in the text) and `tfidf` (tf × idf, with idf = ln((1 + N) / (1 + df)) + 1, scikit-learn's smoothed form), and a `norm` key (`none`, `l1`, `l2`) that divides each weighted vector by its norm after the weighting, on every mode. `norm` defaults to `l2` for `log1p` and `tfidf`, and to `none` for `binary`, `frequency`, `sqrt_frequency` and `counts`, whose values do not change. `tfidf` takes `tf` (`counts` by default, `log1p` or `binary`) and `document_frequencies`, required: the number of reference texts and, per token id, the number containing it, counted by the user with the same tokenizer (DQM-ML fits nothing), inline or in a JSON file; the documentation shows how to compute it. `tf` or `document_frequencies` with another mode, a count above the number of texts, or a token id outside the tokenizer's vocabulary stops the job at startup. Existing configurations are unchanged and give the same vectors.
* **Added:** A loader can set `id_column: false` to declare that its data has no id column, on purpose: it runs without traceability and without the warning a loader without `id_column` logs; its rows in the features output carry no id, as for a loader without `id_column`. The warning for a loader without `id_column` now says that `id_column` will be required in the next release and names both choices: `id_column: <column>`, or `id_column: false`. Configurations that set `id_column` are unchanged.
* **Added:** Time Series. A loader with a `series` block (`series_id_column`, `timestep_column`, `channels`, `read_window`, `sample`, `missing_values`) reads its rows as the steps of Series, `read_window` rows at a time, and the job builds one Features row per Sample: with `sample: window`, Windows of `read_window` steps side by side (a Series shorter than a Window and the steps left at its end form no Sample); with `sample: series`, each whole Series, whatever its length (a Series longer than `read_window` waits for the next reads; nothing is dropped). A batch holds complete Series. Each Sample row carries the Series id, each channel as a list of values in timestep order, the constant step (`<timestep_column>_step`, in seconds for timestamps and durations) and, for whole Series, the number of steps (`<timestep_column>_length`). The job stops, naming the loader and the Series, when the rows of a Series are not contiguous (the documentation gives a one-off sort), when two steps share a timestep, when the steps are not regular (no tolerance; floats compared at float precision), when a column other than the channels varies inside a Series, and, with `missing_values: fail` (the default), on a null or NaN in a channel (`drop_sample` leaves the Sample out instead). Each Series is sorted by its timestep. The counts (Series read, Samples, Series reordered, longest Series, Samples dropped, and with Windows the short Series and leftover steps) are logged and written to the metrics output as `series_*` columns. On a series loader, `id_column: <column>` and `batch_size` stop the job at startup (the Series id identifies the rows; `read_window` sets the reads), a metrics processor naming a channel in `columns.input` stops it, for every loader of the job, and the message says to run the metric (Completeness, for example) on the step rows in a separate job, with a loader without `series:` (a pattern or an empty `input` leaves channels out with a warning), Representativeness with `distribution: normal` or `uniform` and no `distribution_params` stops it (see the Representativeness entry under *Changed*), and no processor may be named `series`. For processor authors, `dqm_ml_core.utils.series` (`to_windows`, `to_series`, `series_slices`) reads the channels as arrays, and `Processor.use_series` and `Processor.check_series_loader` give the loader's `series` block. The *Concepts* page defines Series, channel, Window, `read_window`, regular steps and the two Samples, in the terms of the kcai-data-sampling terminology, and states that DQM-ML reads one step per row and reads Series rather than generating samples; the *Batch Contract* page, now in the Developer Guide, gives the `window` and `series` sample units. Loaders without `series` are unchanged.
* **Added:** A features processor `angle` (in `dqm-ml-encoders`) writes the sine and the cosine of numeric columns holding angles, as `<column>_sin` and `<column>_cos` (float64), so that angles on both sides of the wrap are close: 359° and 1° average to 180° as numbers, but to 0° on the circle. `columns.input` takes names or patterns, `columns.exclude`, `prefix` and `suffix` apply as for `image_features`, and `unit` (`degrees` or `radians`) is required, since a wrong unit gives other values without any error. A null angle gives null outputs. On a time Series loader, a channel (a list of angles per Sample) gives two list columns of the same kind (`FixedSizeList` for Windows, `LargeList` for whole Series) with float64 values, which the processors after `angle` read as channels. The documentation page *Angle* says how to use the two columns: histograms (Representativeness) read the angle itself; distances (Domain Gap) read the two columns together, as a pair, since 359° and 1° are far apart as degrees for a Wasserstein distance or an MMD but close as (sine, cosine): a `pca` stacks them into one Embedding, with identity components for the angle alone, or with the model's other inputs, mean and scale, and the Domain Gap reads it. Existing configurations are unchanged.
* **Added:** A features processor `series_features` (in `dqm-ml-encoders`) summarizes each channel of each Sample of a time Series loader, Windows or whole Series of any length: the `mean`, `std` (population, `ddof=0`), `min`, `max` and `median` of its values (`<channel>_mean`, ...), of its first and second derivatives (`<channel>_d1_<stat>`, `<channel>_d2_<stat>`: forward differences divided by the constant step, per second for timestamps) and of its cumulative integral (`<channel>_int_<stat>`: trapezoid rule from 0, its last value the total over the Sample), as float64 columns, one row per Sample, which the metrics read as any column. `features` (`statistics`, `derivatives`, `integral`, all by default) selects the groups; `columns.input` defaults to every channel of the loader and also reads the list columns written by `angle` on a channel (`<channel>_sin`, `<channel>_cos`); `columns.exclude`, `prefix` and `suffix` apply as for `image_features`. A loader without `series` stops the job at startup, as does `read_window` below 3 with `sample: window` and the derivatives on; with `sample: series`, a Series shorter than 3 steps stops the job, naming it, when the derivatives are on. All the Samples of a batch are computed at once, each on its own values: the results do not depend on the batches. For processor authors, `Processor.check_row_loader` lets a processor refuse a loader without `series` at startup. Existing configurations are unchanged.
* **Added:** A features encoder `fourier` (in `dqm-ml-encoders`) turns each Sample of a time Series loader into the magnitudes of the first Fourier coefficients of its channels, for a Domain Gap between the rhythms of two datasets: each channel minus its mean (`detrend: constant`, or `none`), multiplied by a periodic Hann window (`taper: hann`, or `none`), transformed with `scipy.fft.rfft` along the steps; coefficients 1 to k kept (`keep.first`, 16 by default, at most W/2 for Samples of W steps, one warning when capped; coefficient 0, the mean, left out), as amplitudes in the unit of the channel (`values: magnitude`) or `ln(1 + amplitude²)` (`values: log_power`). The output is one `FixedSizeList<float32>` column of width k × channels named after the processor, channel-major (the k values of the first channel of `columns.input`, then of the next), which `domain_gap` reads as any Embedding. `columns.input` defaults to every channel of the loader and also reads the list columns written by `angle`; `columns.exclude`, `prefix` and `suffix` are rejected, as on the other encoders. Every Sample must have one width and one step: whole Series of different lengths stop the job (read them with `sample: window`, or resample them before DQM-ML), as do Series with different steps, and a later selection whose width, step or channels differ from the first Samples encoded in the job, naming the Series and the selection of both. A whole Series of 1 step, a missing or infinite value and a loader without `series` stop the job too. For processor authors, `Processor.use_selection` gives the name of the next selection. Existing configurations are unchanged.
* **Added:** `pca` reads several vector columns, concatenated in the order of `columns.input` (all the values of the first column, then of the next), and list columns that are not fixed-size when each holds lists of one length on every row. On a time Series loader, its input is the channels of each Sample, flattened channel-major (all the steps of the first channel, then of the next): Windows, or whole Series all of one length; the user fits the PCA outside DQM-ML on vectors built in the same order. Whole Series of different lengths in a batch stop the job, naming two Series and their lengths, and the message says to time-normalise the Series to one number of points before DQM-ML or to read them with `sample: window`. The *PCA* documentation page has a *Series* section: channel-major order, one width, time normalisation and per-Sample standardization done by the user before DQM-ML, the duration kept as a column; a new example, `examples/config/series_pca_gap.yaml`, reads climbs resampled to 8 points, with their duration, and measures the gap between two splits on the projection (its data, `series.parquet`, is written by `examples/script/generate_data.py`). Vector and scalar columns still cannot be mixed; the message now names one of each. A `mean` with more values than the scalar input columns now stops the job at the first batch instead of at startup (a vector column may give the extra width). The `tsne` encoder reads its inputs the same way, but its startup check still requires one input column per map dimension with several inputs. Existing configurations give the same projections.

### Changed

* **Changed:** `image_features` entropy is in bits (log base 2), the usual unit for an image histogram: at most 8 with the default 256 bins, as the documentation's range says. Before, it was in natural log (at most 5.55 with 256 bins). Every `image_features` user is affected, with `normalize: true` or `false`: entropy values are multiplied by 1.4427 (1 / ln 2); recompute stored entropy values and thresholds. Luminosity, contrast and blur do not change.
* **Changed:** `image_features` `normalize: true` (still the default) scales gray levels to [0, 1] as gray / 255, the same scale for every image, as documented. Before, it stretched each image between its own darkest and brightest pixel, so a change of the whole image (a·I + b) left the four features unchanged, and one saturated pixel set the scale of the whole image. `clip_percentiles` now clips each image to its percentiles without stretching that range to [0, 1]. Every `image_features` user of the default is affected: luminosity, contrast and blur values change (contrast drops with `clip_percentiles`), entropy only with `histogram.bins` below 256; recompute stored values and thresholds. `normalize: false` is unchanged. Luminosity, contrast and entropy are now the same under both settings; only blur differs, on [0, 1] under `true` and on 0–255 under `false` (65,025 times larger).
* **Changed:** `image_features` computes blur with the image mirrored about its edge pixels (OpenCV's `BORDER_REFLECT_101`), with both `laplacian_kernel` values and whatever `normalize`. Before, the convolution padded the image with black, so every border pixel saw a dark frame: a flat image got a blur above 0 that grew with its brightness and shrank with its size (about 116 for a bright HD image on the 0–255 scale, above the documented "blurry" threshold of 50). Every `image_features` user is affected: blur values change, most on small, bright or flat images and on images with detail at the border; recompute stored blur values and thresholds. Luminosity, contrast and entropy do not change.
* **Changed:** Every processor follows one rule for its input columns, checked before any batch. A column named in `columns.input` of a `metrics` processor that is in no loader's data and that no features processor produces now stops the job at startup like the `features` and `gap` processors, naming the processor and the column, with the available columns and the closest name, even with `on_missing_column: silent_fail` (before: a bare `KeyError` at the first batch, or with `silent_fail` a warning per batch and a job ending without these metrics). A named column that some selections lack follows `errors.tabular.on_missing_column`, then `errors.default`, then `fail_fast`, for every processor, and `features.errors` and `gap.errors` now accept `default` and `tabular.on_missing_column` to override it per interface. With `fail_fast`, the default, the job stops naming the processor, the selection and the column: a job naming a column that only some of its loaders have, such as an image column next to a CSV table, now stops; add `errors.tabular.on_missing_column: silent_fail` to keep it running (before: `image_features` and `features_embeddings` skipped it with a warning per batch whatever the policy, the `metrics` processors stopped with a bare `KeyError` or, with `silent_fail`, warned per batch, and the encoders, `text_embedding` and `domain_gap` stopped with an error naming neither the selection nor the policy). With `silent_fail`, one warning names the processor, the selection and the column; a processor computing per column (`completeness`, `image_features`, ...) computes the columns present and leaves the missing column's cells empty, while a processor left with no named column, or that cannot compute without it, gives no result for that selection: no feature column, empty metrics cells, no gap pair including it, and the processors reading its output lack it there in turn. Loaders that report the columns of their data, as the built-in loaders do, are checked at startup even next to a loader that does not; the selections of a loader that does not, such as a third-party loader, are checked on their first batch with the same policy (before: one such loader turned the startup check off for every loader). A pattern or `exclude` entry that matches no column logs a warning naming the processor and the pattern (before: silent for most processors), and a processor left with no column stops the job at startup.
* **Changed:** `gap.compute.device` no longer stops the job at startup: it logs a warning that the key has no effect, as the gap processors run on CPU only. Configurations that set it now run; results do not change. `compute.device` on `metrics` and every other unread interface key still stop the job.
* **Changed:** `domain_gap` `wasserstein_1d` clips values outside `summary.histogram.range` into the edge bins, as documented; before, it dropped them, so mass leaving the range did not count (20 % of outliers far outside barely moved the score). Scores change when some values fall outside the range: recompute stored `wasserstein_1d` scores and thresholds. The result reports the share of clipped values per side (`wasserstein_1d_outside_source`, `wasserstein_1d_outside_target`), and the range warning fires from 1 % of values outside (it was more than half).
* **Changed:** `representativeness` with `distribution: normal` or `uniform` estimates the target's mean and standard deviation (min and max for `uniform`) from every row of the selection, in one pass, when `distribution_params` is not given, and the result no longer depends on the batch size. The bins are still cut on the first batch. Before, the default (`mean_std_estimation: from_first_batch`) estimated them on the first batch only and read its sampling error as a mismatch of the whole dataset: on rows that follow the target, chi-square flagged about half of the datasets larger than one batch at alpha 0.05 (50 % at 100,000 rows in the default batches of 10,000). Every `normal` or `uniform` processor that estimated its parameters from the data is affected: chi-square and GRTE values change on data larger than one batch, and KS values change on any data (its curve now uses the parameters of all the rows, not of the KS samples); recompute stored values and thresholds. The earlier results cannot be reproduced: the first-batch estimate is removed with `mean_std_estimation` (next entry). The documentation no longer recommends lowering `alpha` as the sample size grows.
* **Changed:** `representativeness` no longer has `mean_std_estimation` (breaking): with `distribution: normal` or `uniform`, the target's parameters come from `distribution_params` when it is given, else they are estimated from all the data, as with the former default. A configuration that sets `mean_std_estimation` stops at startup with what to write instead: `user_provided` → keep `distribution_params` and remove the key; `from_all_data` → remove the key; `from_first_batch` and `per_batch` are removed, since both depended on how rows fall into batches (`from_first_batch` read the first batch's sampling error as a mismatch of the whole dataset, `per_batch` fitted each batch on its own and missed a drift of the mean); remove the key, or give `distribution_params`. `distribution_params` is no longer ignored with a warning: giving it chooses the given parameters, and every analyzed column then needs its row. With `distribution: uniform` and `distribution_params`, the bin edges span the given `min` and `max` only; before, they were stretched to the first batch's min and max. Values outside the given range are counted in the outer bins, where the target expects none: chi-square, GRTE and Shannon entropy values change when data falls outside the given range, and only then. On a series loader, `normal` and `uniform` require `distribution_params` and stop the job at startup without them: the bins would be cut on the first batch, which may hold a single Series. The default and given parameters with `normal`, and `custom`, give the same results as before.
* **Changed:** `representativeness` with `distribution: custom` runs a two-sample chi-square: the homogeneity test of the reference counts and the observed counts (2 × k table, on the bins where either count is positive, k − 1 degrees of freedom), so the reference is read as a sample, not as exact proportions. Before, chi-square took the reference proportions as exact and its false alarms grew with the size of the compared data relative to the reference: on data drawn from the reference's distribution, at alpha 0.05, 15 % for an 80 / 20 split and 53 % at equal sizes; the two-sample test stays at alpha whatever the sizes. Observed values in bins where the reference has no value now count in chi-square (before, they were left out; they are still reported as `observed_in_empty_reference_bins`). Every `custom` processor running `chi-square` is affected: its statistic, p-value and interpretation change; recompute stored values and thresholds. Reference counts must be the counts as produced, not rescaled. GRTE and Shannon entropy do not change. The documentation now says that with `normal` / `uniform` the default fits the target to the data checked, so it checks a shape, not a reference: comparing with a reference dataset is `custom` (or `distribution_params` with that dataset's parameters).
* **Changed:** The `representativeness` documentation warns that `expected_counts_method: monte_carlo` gives invalid chi-square p-values: its expected counts are a histogram of random draws, as noisy as the data, so on rows that follow the target chi-square flags about half of the datasets at alpha 0.05 (`cdf`, the default: 4.8 %), and GRTE gets the same noise. Before, the documentation called it legacy behaviour, useful to compare with earlier results. Nothing changes in the code: keep `cdf`.
* **Changed:** The documentation, the configuration schema descriptions and the messages use one word per notion: the `image_features` processor is called Image Features (it was also called Visual Features), the gap results are the gap output (not "delta"), and the American spelling of the `normalize` key is used throughout (gray, color, normalized; a startup error and two `domain_gap` warnings change wording). The schema description of `gap.outputs.pairwise` now says what it does: it adds a `source_target` column. No configuration key changes, and no value changes.
* **Changed:** The documentation, the configuration schema descriptions and the messages use one term per notion for selections, loaders, rows and samples: a named subset a loader produces is a **Sample Selection** (**Data Selection** keeps its general meaning, and names the page of the `dataloaders` section); one entry of the `loaders` list is a loader (`dataloader` names the configuration key only, "data loader" the general notion); the table is made of rows, and a sample is a **Sample**. The pages of the processors you configure take their name only (Completeness, Image Features, Text Tokens, …, no longer "Completeness Metric" or "Text Tokens Encoder"), and the links to their sections of the features configuration page change accordingly. Messages that change wording: an unknown loader `type` now says "Loader '<name>' has invalid type" (was "Dataloader"), the failure-rate error counts images (was samples), and the job start log counts loaders. The schema describes `ks.sample_size` and `ks.min_sample_size` as the most and fewest values drawn per batch for the KS test. No configuration key changes, and no value changes.

### Deprecated

* **Deprecated:** Running a loader without `id_column` and without `id_column: false` is deprecated: `id_column` will be required on every loader in the next release. Such a loader still runs, with the same results, and logs one warning at startup; set `id_column` to the column that identifies the rows, or `id_column: false` to run without traceability.
* **Deprecated:** The `features_embeddings` processor type is renamed `image_embedding`, named like `image_features` and `text_embedding` by its input and output (`features_embeddings` named every processor producing embeddings, not the image one). `type: features_embeddings` still runs, with the same results, and logs one warning at startup: it is deprecated and will be removed in the next release; replace it with `type: image_embedding`. The configuration schema accepts both and marks the former name deprecated. The plugin registry (`dqm-ml list`, entry point group `dqm_ml.features`) lists `image_embedding` only: code looking the processor up in the registry by its former name must use the new one. The `domain_gap` error on a column that is not an embedding and the `columns.prefix` / `suffix` error now name `image_embedding`. The examples and the documentation use the new name; the documentation page is *Image Embedding* (`metrics/image_embedding.md`, before `metrics/features_embeddings.md`). The Python classes keep their names (`ImageEmbeddingProcessor`, `FeaturesEmbeddingsProcessorConfig`). Results do not change.

### Fixed

* **Fixed:** The configuration examples of the documentation and of `examples/` are valid and up to date: placeholders replaced by values, keys moved where the configuration reads them (a root `outputs`, `features` written as a list, `n_layer_feature` outside `model`), quoted `dataloaders.pairs` patterns holding `?` or `[...]` (YAML does not read them unquoted in a `[...]` list), no `grayscale` key in the README examples (it has no effect), and the quick start CSV with its four rows. `examples/config/representativeness.yaml` now writes its results, `config_v2.yaml` gives its gap the embedding column its features write (`img_crop_embedding`), the `wasserstein_1d` scenario examples set `summary.histogram.range` to the scale of their embeddings (no clipping warning), and the scenario pages show the values the current code gives. Every loader of the documentation examples, of `examples/getting_started` and of the package READMEs sets `id_column`, so none warns at startup (the quick start CSV and the README data generators gain an id column; the results shown do not change), and the S3 `storage` example of the global configuration page shows one authentication strategy, the others commented out, since keys and a role to assume cannot be combined. No change in the code.
* **Fixed:** A loader without its own `storage` now reads through the root `storage` when `dataloaders.storage` is not set, as documented: the root `storage` is the default of every loader and output writer. The precedence for a loader is its own `storage`, then `dataloaders.storage`, then the root `storage`; the output writers are unchanged (the interface `storage`, then the root one). Before, the loaders ignored the root `storage` and read local files. A configuration with an S3 root `storage` and local loaders without their own `storage` now reads those loaders from S3: set `storage: {type: local}` on those loaders (or on `dataloaders`) to keep reading local files.
* **Fixed:** The `image_features` `batch_size` warning is checked at startup on the configuration: it fires when a loader's `batch_size` (10,000 when unset) is smaller than the processor's `batch_size`, once per such loader, naming both sizes and the loader. Before, it compared `batch_size` with the rows of the first loader batch received, so a filter, a split or a small file warned on a correct configuration (the `full_story` example did), advising to raise a loader `batch_size` that was already large enough. Results do not change.

## 2.1.0 — Encoders, domain gap on any embedding, configuration cleanup

### Issue ticket number and link

* fix: [#30](https://github.com/Safenai/dqm-ml-workspace/issues/30) - Add metric to compute discrete distributions (histogram) of columns
* fix: [#66](https://github.com/Safenai/dqm-ml-workspace/issues/66) - Use of domain gap metric, generating blank parquet file without any error message
* fix: [#80](https://github.com/Safenai/dqm-ml-workspace/issues/80) - Pass explicit bins in representativeness parameters

### Added

* **Added:** The `dqm-ml-encoders` package, installed by `dqm-ml[encoders]` (openTSNE, scikit-learn and the Hugging Face `tokenizers` library; no extras). dqm-ml fits nothing: each encoder takes its parameters, map, tokenizer or model in the configuration, and writes one vector column named after the processor. A null, NaN or infinite input value stops the job, naming the column. Encoders reject `columns.exclude`, `prefix` and `suffix`.
* **Added:** `pca` projects columns, or one vector column, on principal components given inline under `encoder` (`mean`, `components`, optional `scale`, `whiten` with `explained_variance`).
* **Added:** `tsne` places each row on a t-SNE map built with openTSNE and saved with pickle or joblib (`encoder.path`), for viewing; `transform` holds openTSNE's placement settings.
* **Added:** `text_tokens` counts the tokens of one text column over the whole vocabulary of a Hugging Face tokenizer: a built-in name (`bert-base-uncased`, `bert-base-multilingual-cased`, `camembert-base`, downloaded at a pinned commit) or a `tokenizer.json` path.
* **Added:** `text_hashing` hashes the word or character n-grams of one text column into `n_features` values with scikit-learn's `HashingVectorizer`.
* **Added:** `text_embedding` (in `dqm-ml-pytorch`) turns one text column into the sentence embeddings of `antoinelouis/french-me5-small` at a pinned commit (384 values), on `compute.device`; the model is downloaded at first use. `dqm-ml-pytorch` now depends on `sentence-transformers`.
* **Added:** `dataloaders.pairs` sets the pairs compared by the gap processors: `include` and `exclude` lists of selection names, with wildcards (`*`, `?`, `[...]`). Without it, every pair is compared. A name that is not a selection stops the job at startup.
* **Added:** The `distribution` processor counts each column on bins declared per column, `bins` equal-width bins between a `min` and `max` or explicit `edges`, and writes the histograms to the metrics output (`{column}_hist_*`), with the share of values per bin (`{column}_hist_proportions`). Two runs on different data use the same bins and can be compared.
* **Added:** `representativeness` with `distribution: custom` compares the data with reference histograms given inline under `reference` (a list of `{column, edges, counts}`, for example copied from the output of a `distribution` processor). The histograms are checked at startup (lengths, increasing edges, a positive total), and every compared column needs an entry. `kolmogorov-smirnov` is rejected with `custom` (it needs the values of the reference, which a histogram does not hold); the default `metrics` is then `chi-square`, `grte` and `shannon-entropy`, and a `ks` block is rejected.
* **Added:** A decoder `mode` (`RGB` or `L`) sets the image mode for every processor reading the column; `L` is grey with BT.709 weights. An `image_features` processor reading that column with other `luminosity_weights` stops the job at startup.

### Changed

* **Changed:** `domain_gap` `cmd` compares central moments per dimension of the embedding, as in the original definition of the method, and works on every embedding the gap accepts. Before, it grouped values by image channel and ran on ResNet layers only. On the same image embeddings the score differs: recompute stored `cmd` scores and thresholds. A warning is logged when most values of a column are above 4.6 in absolute value, where the moments carry almost no information. `cmd` no longer needs `summary.store_embeddings`.
* **Changed:** Every package requires `dqm-ml-core>=2.1.0.dev0` (2.1.0 or one of its pre-releases; it was `>=2.0.0`), and the `dqm-ml` extras (`job`, `pytorch`, `images`, `encoders`) require the same version of their package. Upgrading one package now upgrades the core, which the 2.1.0 packages need.
* **Changed:** `compute.threads` caps the CPU threads of the job (pyarrow pools, torch, openTSNE) and is unset by default (it was 4, used for reading only). An interface `threads` applies while its processors run.
* **Changed:** A loader's `id_column` is the row identifier: it must exist and hold no null, is always written to the features output (an `exclude` matching it is refused), and the output metadata `dqm_ml.id_columns` maps each loader to it. A loader without `id_column` logs a warning; it becomes required in the next major release.
* **Changed:** `columns.prefix` and `columns.suffix` are rejected on the processors that ignored them (all but `image_features` and `features_embeddings`).
* **Changed:** `domain_gap` with several `columns.input` is rejected for every metric but `cmd` (the others used the first column only): use one processor per embedding. A pattern matching several columns is rejected the same way.
* **Changed:** `image_features` and `features_embeddings` require `columns.input`. Before, `image_features` without it produced nothing, and `features_embeddings` read every column.
* **Changed:** `cmd` `feature_weights` is rejected with a pattern in `columns.input` (the weights were reset to 1.0).
* **Changed:** `image_features` `laplacian_kernel` accepts `3x3` or `5x5` only (any other value silently gave 3×3).
* **Changed:** `domain_gap` (but `cmd`) stops with an error listing the columns left when `input` and `exclude` do not leave exactly one.
* **Changed:** Unknown names are rejected at startup, with the accepted values: `diversity.metrics` (`simpson`, `gini`, `shannon`, `richness`), `representativeness.metrics` (`chi-square`, `grte`, `kolmogorov-smirnov`, `shannon-entropy`), `distance.metric` and `distance.evaluator` (`mse`, `mae`). Before, an unknown metric was skipped and an unknown evaluator gave `mae`.
* **Changed:** `representativeness` `mean_std_estimation: from_all_data` is rejected at startup (it is not implemented; use `user_provided`). Before, `normal` failed after the data was read and `uniform` silently estimated from the first batch.
* **Changed:** `domain_gap` rejects `summary` settings that leave the metric without its statistics: `store_embeddings: false` with `mmd_rbf`, `mmd_poly` or `pad`; `collect_sum_outer: false` with `fid`; `summary.histogram` with any metric but `wasserstein_1d`.
* **Changed:** A label left out of a `representativeness` `interpretation` block keeps its identifier (`follows_distribution`, …), as without the block. Before, it took a second set of defaults (`fits target`, …).
* **Changed:** An interface `compute` or `errors` key that no processor of that interface reads is rejected at startup, naming where to set it: `log_level` and `progress_bar` (root `compute`), `device` on `metrics` and `gap`, `max_memory` on `metrics` and `gap`, `errors.images.*` and `max_failure_rate` on `metrics`, `errors.tabular.on_file_not_found` (root `errors`, read by the loaders), and every `gap.errors` key. A `features` or `gap` processor stops the job at startup on a named input column in no loader's data, and skips with a warning a column some selections lack, so `on_missing_column` is accepted on `metrics` only. Before, these keys were accepted and had no effect.
* **Changed (breaking):** Images are read by the loaders, through the loader's `storage` (or `dataloaders.storage`) and the decoder `prefix`. Before, `image_features` and `features_embeddings` read them through the `features` storage (or the root `storage`). A job reading images from S3 sets the storage on its loaders; an interface `storage` now only writes that interface's outputs.
* **Changed (breaking):** `sample_path` is replaced by `decoders`: move each `sample_path` entry to `decoders` and add `type: image`. A string value is a path read through the loader's `storage`, with `prefix`; bytes are kept. A decoder column absent from a data file stops the job before any row is read (`sample_path` skipped it silently).

  ```text
  # before                         # after
  sample_path:                     decoders:
    - column: image_path             - column: image_path
      prefix: /data/images             type: image
                                       prefix: /data/images
  ```
* **Changed:** The domain gap benchmarks download their COCO-2017 subset (2,000 train images of ten animal classes) directly from the COCO servers into `~/.cache/dqm-ml/coco-2017` (or `DQM_ML_COCO_DIR`); `fiftyone` is no longer a test dependency.

### Fixed

* **Fixed:** Several `domain_gap` processors in one job each compute from their own embedding. Before, they shared their batch statistics, so a score could be computed on another processor's embedding, without warning. With more than one gap processor, their output columns are prefixed with the processor name.
* **Fixed:** `domain_gap` sums embeddings in 64-bit floats. Before, sums of 32-bit embeddings were computed in 32 bits: on data with a large offset, the variance used by `klmvn_diag` and `fid` could come out negative and was silently replaced by a tiny value, giving wrong scores.
* **Fixed:** Two loaders giving the same selection name (a loader `coco` split on `train` and a loader `coco_train`) stop the job at startup, naming both loaders. Before, the second selection's metrics overwrote the first's.
* **Fixed:** A job setting `columns.rename` on any processor no longer crashes at startup (`ColumnsConfig` "rename.0.from Field required"). `rename` renames a computed feature of `image_features`; other processors accept it and keep their column names.
* **Fixed:** `errors.max_failure_rate` is the share of failed images among all images processed, checked after each batch. Before, any value below 1 stopped the job at the first failed image.
* **Fixed:** An interface `errors` block overrides only the keys it writes, for that interface only. Before, it reset `default` and `max_failure_rate` and changed the root block seen by the other interfaces.
* **Fixed:** `image_features` and `features_embeddings` apply the same image policy to the same failure: format not recognized → `on_unsupported_format`, truncated or corrupt image → `on_decode_failure`, failure after decoding → `on_transform_error`.
* **Fixed:** `errors.default` is now the action of every policy left unset (it was never read).
* **Fixed:** Loaders read the images and apply one policy: `errors.tabular.on_file_not_found` (`fail_fast` by default) for a missing image file or data file, `errors.images.on_decode_failure` for other image read errors. Before, a missing image followed `on_file_not_found` in `image_features` but `on_decode_failure` and `on_transform_error` in `features_embeddings`, and a missing data file always stopped the job.
* **Fixed:** A CSV loader with a `storage` reads its CSV file through that storage. Before, it read the CSV file from the local disk only.
* **Fixed:** A CSV loader reads `batch_size` rows at a time; every column keeps one type in every batch. Before, it read the whole file as one batch.
* **Fixed:** A features output `include` naming a generated feature no longer crashes; generated features are always written.
* **Fixed:** A features output file written once for several selections keeps each row's values when selections have different columns (missing ones are null). Before, the columns were concatenated independently.
* **Fixed:** An interface `compute` block replaces only the keys it writes, for its processors (seed, device, threads). Before, it was not read.
* **Fixed:** `compute.seed` seeds `representativeness` sampling and the `pad` classifier (both used 42 whatever the seed). With the default seed 42, results are unchanged.
* **Fixed:** `features_embeddings` `model.device` wins over `compute.device` (it was the other way round); an explicit `cuda` on a machine without a GPU stops the job at startup, naming the level.
* **Fixed:** A features output `path` with a single `{}` no longer overwrites the first part when `max_memory` splits a selection; later parts get a `-1`, `-2`… suffix.
* **Fixed:** Every processor resolves `columns` the same way: `input` (names and patterns), then `exclude`. Before, `completeness`, `diversity`, `representativeness` (`normal`, `uniform`) and `image_features` ignored patterns and `exclude`, and `domain_gap` ignored `exclude`. An `exclude` removing a column written in `input` logs a warning.
* **Fixed:** `completeness` reports only its own columns. Before, it also counted the columns selected by the other metrics processors.
* **Fixed:** A parquet loader with a `split` or `filters` reads every column when a processor input is a pattern, also with a features output `include`. Before, it read only the split, filter or included columns.
* **Fixed:** `image_features` computes and writes only the listed `features` (all four by default). Before, `features` was not read.
* **Fixed:** `image_features` `batch_size` caps the images decoded at once: each loader batch is worked through in groups of that size, with the same results. Above the loader batch size, the whole loader batch is used and a warning says so. Before, `batch_size` was not read.
* **Fixed:** The `domain_gap` docs name the `summary.histogram` keys (`dims`, `bins`, `range`); the Wasserstein example used keys the configuration rejects.
* **Fixed:** `wasserstein_1d` scores embeddings narrower than `summary.histogram.dims` (64 by default) on all their dimensions, and writes the number of dimensions used as `wasserstein_1d_dims`. Before, it gave no score ("hist_counts length mismatch") on any embedding narrower than `dims`. A `dims` set above the width logs one warning; source and target of different widths stop the job with both widths.
* **Fixed:** `image_features` converts every RGB image to gray with `luminosity_weights`, default BT.709 as documented (the primaries of sRGB), whatever `grayscale`: one floating-point weighted sum, rounded to 8-bit levels. Before, the weights were ignored with the default `grayscale: true` (PIL "L", BT.601, was used), and `grayscale: false` used BT.709 without rounding. Default results change on RGB images; set `luminosity_weights: bt601` to get the former default values (PIL "L", to 4 decimals). `grayscale` is kept and has no effect.
* **Fixed:** `representativeness` reads `distribution_params` only with `mean_std_estimation: user_provided`, as documented; with another mode a warning names the mode used and the parameters are ignored. Before, a `mean`, `std`, `min` or `max` there overrode the estimate in every mode. With `user_provided`, a row on a column that is not analyzed is an error (it was ignored).
* **Fixed:** `representativeness` with `distribution: uniform` counts every value: the bins get an outer bin at each end (expected count 0) for the values of later batches outside the first batch's range. Before, those values were dropped from the histogram but counted in the total, so GRTE compared counts that did not add up.
* **Fixed:** `representativeness` `mean_std_estimation: per_batch` compares each batch with the target around its own mean/std (min/max for `uniform`): each batch adds its observed and expected counts on the first batch's bins, chi-square, GRTE and Shannon entropy use the sums, and KS uses the mixture of the per-batch curves weighted by row count. Before, the bins and expected counts used one mean/std estimated from all KS samples, and with neither KS nor chi-square in `metrics` the target fell back to mean 0, std 1. A drift of the mean across batches is not detected, by design.
* **Fixed:** `representativeness` collects KS samples only when `kolmogorov-smirnov` is in `metrics`; `ks.*` changes no other metric.
* **Fixed:** A metrics processor input column absent from the data follows `errors.tabular.on_missing_column`, then `errors.default`, then the documented default `fail_fast`. Before, `default` was not read and, without an `errors.tabular` block, the column was skipped with a warning. Set `on_missing_column: silent_fail` to keep the warning.
* **Fixed:** A column named in `columns.input` of a `features` or `gap` processor (a name, not a pattern) that is in no loader's data and that no features processor produces stops the job at startup, naming the processor and the column, with the available columns and the closest name. Before, `image_features`, the image Embedding and the gap processors skipped it with a warning on every batch and the job could finish without their features or scores. A column present in some loaders only (an image column of a job that also reads a CSV table) is still skipped, with a warning, in the selections that lack it.
* **Fixed:** `representativeness` `shannon-entropy` is the entropy (natural log) of the observed counts per bin, as documented: data concentrated in a few bins scores low, data spread evenly over `b` bins scores up to ln(b). Before, it was the entropy of the expected counts, ln(bins) with the `normal`, `uniform` and `user_provided` targets whatever the data, so the label never changed (the docs also said log₂). Data that follows the target keeps its value (2.30 for 10 bins); other data scores lower and can change label.
* **Fixed:** `features.compute.max_memory` replaces the root `max_memory` for the features output. Before, it was not read.

## 2.0.2 — Python 3.11 minimum, Python 3.14 support, dependency refresh

### Breaking Changes

* **Dropped:** Python 3.10 support (end-of-life October 2026). Minimum is now Python 3.11.
* **Raised:** Minimum versions for core dependencies (NumPy, Pandas, SciPy, PyArrow, Pydantic, Pillow, torch, torchvision, scikit-learn).
* **Raised:** `dqm-ml` and related packages now require `dqm-ml-core>=2.0.0`.

### Added

* **Added:** Python 3.14 support in compatibility CI and nox sessions.

### Changed

* **Updated:** Refreshed `uv.lock` and development tooling dependencies.
* **Updated:** Replaced `str, Enum` with `StrEnum` for `TransformType`.
* **Removed:** Legacy Python <3.11 entry-point fallback in the plugin registry.
* **Fixed:** Implicit string concatenation bugs in test error messages.

### Fixed

* **Pinned:** `pytest<9` until `pytest-sugar` supports pytest 9.

## 2.0.1 (2026-07-20) — Fix pytorch extra, add meta-package scenarios

* **Fix:** `pytorch` extra in `pyproject.toml` incorrectly depended on `dqm-ml-images` instead of `dqm-ml-pytorch`
* **Added:** Meta-package test scenarios (10–13) exercising `dqm-ml[job]`, `[pytorch]`, `[images]`, and `[all]` extras end-to-end
* **Removed:** `test_pypi_prerelease.sh` — temporary script used while test.pypi.org configuration was not ready; now superseded by `test_testpypi_prerelease.sh`
* **Improved:** `test_pypi_release.sh` now uses explicit `--index-url` for PyPI resolution
* **Updated:** Packaging documentation to reflect 13 scenarios and script removal

## 2.0.0 (2026-07-17) Release

* merged in main
* tagged 2.0.0

## 2.0.0-rc4 (2026-07-17) — ProcessorRunner improvements, package isolation testing, configurable seeds

This release addresses review feedback from 2.0.0-rc3, enhancing ProcessorRunner with direct image-to-domain-gap support, adding package isolation smoke tests, and introducing configurable test seeds.

### ProcessorRunner Enhancements

* `ProcessorRunner.run_gap()` now accepts raw images directly via optional `features` parameter — compute domain gaps from image bytes without manual embedding extraction.
* New `_df_to_record_batch()` helper for robust DataFrame-to-PyArrow conversion, handling `FixedSizeListArray` for embeddings.
* Renamed `metrics_processors` parameter to `processors` in `run()` for clarity.
* Separated `select_columns` intermediate results from final `batch_features` to avoid metric pollution.

### Package Isolation Testing

* New `tests/packaging/` directory with smoke tests for all 5 packages: dqm-ml, dqm-ml-core, dqm-ml-images, dqm-ml-job, dqm-ml-pytorch.
* Smoke scripts verify imports, basic functionality, and YAML-based execution in isolated virtual environments.
* New `tests/fixtures/packaging_fixtures.py` with `isolated_venv` and `wheels_dir` fixtures.
* New `docs/packaging-tests.md` and `docs/testing.md` documentation.

### Configurable Test Seeds

* New `tests/utils/seeds.py` with `get_test_seed()` function reading `DQM_ML_TEST_SEED` env var (default 42).
* Session-scoped `test_seed` fixture in `tests/conftest.py`.
* Updated ~35 test files and YAML templates to use configurable seeds instead of hardcoded values.
* Seeds injected via `tests/utils/jobs.py:generate_job()` for YAML template generation.

### CI Improvements

* tqdm progress bars suppressed in CI via `TQDM_DISABLE=1` in GitHub Actions and GitLab CI.
* `noxfile.py` now sets `DQM_ML_TEST_SEED=42` in all test sessions.
* `.mise.toml` exports `DQM_ML_TEST_SEED=42` for local development.

### Documentation

* New `docs/testing.md` with test organization, directory structure, and adding tests guide.
* New `docs/packaging-tests.md` with package isolation testing documentation.
* Improved READMEs for dqm-ml-core (+134 lines), dqm-ml-images (+100 lines), dqm-ml-pytorch (+252 lines).

### Bug Fixes

* S3 support fixes in CLI and processor (`dqm_ml_job.cli`, `dqm_ml_job.utils.s3`).
* CI tag regex and PyPI publish workflow fixes.docs/index.md 

## 2.0.0-rc3 (2026-06-30) — Pipeline DAG, Pydantic configs, example notebooks, and documentation

This release introduces a consistent configuration with Pydantic models and validation, adds a topological processor DAG, example notebooks and a user guide, improves domain-gap algorithms and image embedding, and refactors tests to generate synthetic data inline.

### Issue ticket number and link

* fix: [#13](https://github.com/Safenai/dqm-ml-workspace/issues/13) - Example Notebooks
* fix: [#10](https://github.com/Safenai/dqm-ml-workspace/issues/10) - User guide

### Pipeline Refactoring

* Topological sort for processor DAG — generators before consumers — with configurable execution order via `DatasetJob.execute()` → `topological_sort()`.
* Accumulate-then-flush mode for single-path output patterns.
* Memory-threshold parsing and configurable `compute_max_memory`.

### Configuration Models (Pydantic)

* New `dqm_ml_core.models` package with Pydantic models for processor, output, dataloader, and global configs.
* Refactored parquet output writer to use Pydantic config with column exclude list, S3 path-prefix fallback, and `FixedSizeListArray` metric filtering.
* Refactored S3 filesystem with `StorageConfig` model, retry strategies, role-based access, env-var fallback, and checksum validation.

### Domain Gap Improvements

* KLMVN variance-eps dampening and FID epsilon regularization.
* PAD with `CalibratedClassifierCV`.
* CMD multi-channel spatial moments.
* Wildcard embedding column patterns and per-selection path-prefix injection.
* New `dqm_ml_core.utils.matching` with include/exclude pattern resolution.

### Image Embedding

* Multi-input-column support, lazy model loading, auto device resolution.
* Column prefix/suffix, S3 per-column path prefixes, configurable failure handling with rate thresholds.

### Representativeness

* Mean-std estimation, expected-counts method, per-column distribution parameters, improved model validation, path-prefix for sample paths.

### Documentation & Examples

* Restructured docs: flat files → `docs/configuration/*.md`, new metrics documentation, formal concepts page.
* Added scenario example configs, debug pipeline script, and example notebooks for each metric.
* Updated user guide in README with installation, metrics, configuration, and usage sections.
* Schema generation utilities and `docs/schema/config.json`.
* Google-format docstrings across source packages and test files.

### Testing

* New integration tests: batch invariance, pipeline ordering, pipeline scenarios, path prefix, output columns, pipeline data flow, full story, features embeddings.
* New unit tests: matching, registry, representativeness, error policy, output configs, job, pandas loader, embedding edge cases, visual feature columns, domain gap processor, domain gap synthetic ordering.
* New property-based tests: diversity, domain gap, representativeness, and visual features properties, plus visual features stress.
* Stress image fixtures, expanded expected output YAML.
* Updated config templates and benchmark stability improvements.

### Code Quality

* Tests refactored to reduce cognitive complexity
* Synthetic data generated by tests at runtime, replacing 36 stale LFS-tracked test data files (parquet + JPGs).
* Type checking improvements.
* Removed LFS caching steps from CI workflows.
* Cleaned up legacy CLI tests, stale example configs, and outdated documentation.

## 2.0.0-rc2 (2026-06-03) - S3 support, pipeline refactoring, new algorithms, code quality

This release adds S3 filesystem support, refactors the metric pipeline with dependency ordering, introduces diversity metrics and 4 new domain gap algorithms, and improves code quality.

### Issue ticket number and link

* fix: [#18](https://github.com/Safenai/dqm-ml-workspace/issues/18) - Integrate lexical and visual diversity metrics to v2
* fix: [#17](https://github.com/Safenai/dqm-ml-workspace/issues/17) - Integrate categorical data diversity metric to v2
* fix: [#16](https://github.com/Safenai/dqm-ml-workspace/issues/16) - Integrate Domain Gap metric MMD to v2
* fix: [#15](https://github.com/Safenai/dqm-ml-workspace/issues/15) - Integrate Domain Gap metric PAD to v2
* fix: [#14](https://github.com/Safenai/dqm-ml-workspace/issues/14) - Integrate Domain Gap metric CMD to v2
* fix: [#4](https://github.com/Safenai/dqm-ml-workspace/issues/4) - Computed values differ between V1.1.2 and new implementation proposed for domain gap

### S3 Filesystem Support

* Shared S3 utility (`dqm_ml_job.utils.s3.get_s3_filesystem`) with env-var and dict-based configuration.
* S3 support in Parquet data loading, output writing, image embedding, and visual features processors.
* `region` parameter for providers like OVH S3.
* Image loading improvements: S3-first fallback, Parquet-to-Pillow `BytesIO` fix.

### Pipeline Refactoring

* Topological sort for processor ordering (generators before consumers).
* Delta metrics rewritten with PyArrow `concat_tables` instead of manual dict merging.
* Accumulate-then-flush mode for single-path output patterns.
* Dataloader column injection in feature outputs.

### Diversity Metrics (new)

* New `DiversityProcessor` with streaming batch-level computation.
* Four indices: Simpson, Gini-Simpson, Shannon, and Richness.
* Integration test fixtures and synthetic data generators.

### Domain Gap Algorithms (new)

* 4 new delta metrics: **MMD-RBF**, **MMD-Poly**, **PAD**, **CMD** with multi-layer support.
* Image embedding refactoring and visual_features simplification for domain gap pipeline.
* Updated representativeness processor for compatibility.
* New domain gap benchmark suite and expanded integration fixtures.
* Updated configuration templates and documentation.

### .agents/ Refactoring

* Replaced 364-line inline `AGENTS.md` with a shim pointing to `.agents/AGENTS.md`.
* 7 standalone agent files: architecture, code style, git workflow, testing, project docs, and agent guidelines.

### Code Quality & Bug Fixes

* Renamed cryptic variables (`self.fx` → `self.feature_extractor`, `vec` → `sum_fixed_to_vector`, etc.).
* Fixed h1/h2 variable-shadowing bug in Wasserstein loop (was using only first histogram dimension).
* Fixed RepresentativenessProcessor double-count bug (`exp_probs * total_count` squaring total).
* Reduced cognitive complexity below 15 in 5 modules by extracting focused helper methods (diversity, visual_features, domain_gap, image_embedding, job).
* Replaced legacy `np.random.*` calls with seeded `default_rng()` Generator API for reproducible results.
* Fixed type/security issues: missing `gamma="auto"` in SVC, `logger.error` → `logger.exception`, hardcoded `/tmp` → `tempfile.gettempdir()`.
* Fixed `dataset_root_path` being set to string `"None"` instead of Python `None`.
* Consolidated duplicate string literals into module constants; fixed shellcheck `[` → `[[`.
* Added missing docstrings; corrected error message grammar; translated French comments.
* Removed unused Dockerfile and container CI workflow.

### Packaging & Versioning

* Removed pinned version requirements for workspace-level setuptools-scm.
* Fixed package discovery in `pyproject.toml`.
* Configured PyTorch UV index for CPU torch downloads.

## 2.0.0-rc (2026-04-10) - Release Candidate for V2

This release is the V2.0.0 release candidate, featuring major refactoring, security fixes, and documentation improvements.

### Issue ticket number and link

* fix: [#61](https://github.com/Safenai/dqm-ml-workspace/issues/61) - Python 3.10/3.11 compatibility
* fix: [#60](https://github.com/Safenai/dqm-ml-workspace/issues/60) - Fix parquet dataloader with image_path column
* fix: [#59](https://github.com/Safenai/dqm-ml-workspace/issues/59) - Data selection tests for CLI
* fix: [#41](https://github.com/Safenai/dqm-ml-workspace/issues/41) - Security warnings addressed
* fix: [#31](https://github.com/Safenai/dqm-ml-workspace/issues/31) - Test package dependencies upgraded
* fix: [#29](https://github.com/Safenai/dqm-ml-workspace/issues/29) - dqm-ml-pipeline renamed to dqm-ml-job
* fix: [#28](https://github.com/Safenai/dqm-ml-workspace/issues/28) - Tests moved to workspace root
* fix: [#27](https://github.com/Safenai/dqm-ml-workspace/issues/27) - Multi data selection configuration
* fix: [#26](https://github.com/Safenai/dqm-ml-workspace/issues/26) - Domain gap computation for multiple selections
* fix: [#25](https://github.com/Safenai/dqm-ml-workspace/issues/25) - Multiple data selection in same job
* fix: [#24](https://github.com/Safenai/dqm-ml-workspace/issues/24) - Progress messages during post-processing
* fix: [#22](https://github.com/Safenai/dqm-ml-workspace/issues/22) - Output folder auto-creation
* fix: [#11](https://github.com/Safenai/dqm-ml-workspace/issues/11) - MkDocs documentation generation

### Breaking Changes

* **Package rename**: `dqm-ml-v2` → `dqm-ml` (CLI entry point)
* **CLI command**: `dqm-ml-v2` → `dqm-ml`
* **Legacy removal**: Removed dependency on legacy `dqm-ml` submodule

### Security Fixes (10 vulnerabilities fixed)

| Package | Old Version | New Version |
|---------|-------------|-------------|
| strawberry-graphql | 0.287.3 | 0.314.3 |
| tornado | 6.5.4 | 6.5.5 |
| cryptography | 46.0.4 | 46.0.7 |
| requests | - | 2.33.0 |
| pygments | - | 2.20.0 |

CVEs addressed: CVE-2026-35526, CVE-2026-35523, CVE-2026-31958, CVE-2025-47287, CVE-2026-26007, CVE-2026-34073, CVE-2026-37990, CVE-2026-25645

### New Features

* **Test Strategy Documentation**: Comprehensive testing docs in `contributing.md` with mermaid diagrams
* **Git LFS Guide**: Added to `quickstart.md` for development setup
* **Test Fixtures**: Session-scoped fixtures (`coco_data`, `normal_dist`, `uniform_dist`, etc.)
* **Test Utils**: New `tests/utils/` with helpers for files, jobs, plots
* **tqdm dependency added**: Added to `dqm-ml-job` for progress display

### Documentation Improvements

* **AGENTS.md**: New contribution guidelines for AI agents
* **Test Strategy**: Complete testing documentation with diagrams
* **Git LFS Section**: Added to quickstart for large file handling
* **TODO/ROADMAP Sync**: Aligned V1 metrics lists and version references
* **Mermaid Diagrams**: Fixed dependency direction (core ← job, not →)
* **All docs updated**: Replaced `dqm-ml-v2` references with `dqm-ml`

### Documentation Restructuring

* **New CLI Reference**: `docs/cli.md`
* **New YAML Basics**: `docs/yaml_basics.md`
* **New Data Loaders**: `docs/dataloaders.md`
* **New Metrics Computation**: `docs/metrics_computation.md`
* **New Python Compatibility**: `docs/python_compatibility.md`
* **Mermaid diagrams**: Config structure visualization
* **Navigation**: Organized into separate pages in mkdocs.yml

### Technical Changes

* Pinned `mkdocs-jupyter<0.26` to fix api-autonav compatibility
* Refactored `conftest.py` - restructured fixtures
* Added deprecation warning filters for strawberry and fiftyone

### New CLI and Integration Tests

* Test domain gap matrix between class pairs
* Test quickstart examples with completeness config
* New test fixtures and config files in `tests/fixtures/getting_started/`
* Test data: COCO dataset with class information (102+ classes)
* 18 tests added (unit + CLI)

### Python Compatibility (Issue #61)

* **Python 3.10/3.11 support added**
* Fixed `typing.override` import: Changed from `typing` to `typing_extensions` in 9 package files
* Fixed fiftyone lazy import in test fixtures (glob2 SyntaxError workaround)
* Fixed domain gap delta metrics: Handle both pa.Array and scalar returns from compute_delta
* Added `_to_pa_array` helper for robust type conversion in job.py
* CI now tests: Python 3.10, 3.11, 3.12, 3.13
* New documentation: `docs/python_compatibility.md`

### Data Selection Features (Issues #25, #27, #59, #60)

* **split_by configuration**: Create multiple selections from single dataloader based on column values
* **split_values**: Specify values to create selections (e.g., split_by: class, split_values: [dog, cat])
* **filter configuration**: Filter rows by column values
* Fixed parquet dataloader with image_path column handling
* New fixtures: `coco_classes`, `bird`, `elephant` for domain gap testing
* Example configs: `domain_gap_split_2classes.yaml`, `domain_gap_split_top10.yaml`, `domain_gap_matrix.yaml`

### Dependencies Updated

* fiftyone: 1.14.1 → 1.13.0
* torch: 2.10.0 → 2.11.0
* torchvision: 0.25.0 → 0.26.0
* Many other transitive dependencies upgraded

### Testing

* 72 tests passing (18 new tests)
* Integration test fixtures for real data testing
* CLI end-to-end tests
* Test coverage reports available in `docs/reports/`
* Python compatibility tests: 3.10, 3.11, 3.12, 3.13

## 1.1.6 (2026-02-10) - upgrade dependency and security check

This release is dedicated to rename dqm-ml-pipeline as sqm-ml-job, correct security issues detected by github, as well as initiated template for issues, feature and merge request

### Issue ticket number and link

* fix: [#42](https://github.com/Safenai/dqm-ml-workspace/issues/42)
* fix: [#31](https://github.com/Safenai/dqm-ml-workspace/issues/31)
* fix: [#31](https://github.com/Safenai/dqm-ml-workspace/issues/31)

### Other details on several changes

* Security warning regarding dependency used in uv.lock as reference package version
  * `urllib3 "2.6.2" => "2.6.3"` : Decompression-bomb safeguards bypassed when following HTTP redirects (streaming API) High
  * `torch 2.7.1 => 2.10.0` : PyTorch Improper Resource Shutdown or Release vulnerability Moderate
  * `filelock "3.20.1" => "3.20.3"` : filelock Time-of-Check-Time-of-Use (TOCTOU) Symlink Vulnerability in SoftFileLock Moderate
  * `pynacl "1.6.1" => "1.6.2"` : libsodium has Incomplete List of Disallowed Inputs Moderate
  * `virtualenv "20.35.4" => "20.36.1"` : virtualenv Has TOCTOU Vulnerabilities in Directory Creation Moderate

* As `fiftyone` use a deprecated version of `strawberry-graphql` we pin the version to "`strawberry-graphql==0.287.3`

* Other version change associate to uv sync --upgrade
  * default package version used for development and test upgraded, but without increasing min value dependencies

* Remove dependency needed for test from default installation, only install when targeted nox command are executed

* github-code-quality[bot] findings
  * SECURITY.md update
  * `Unkow comand`=> `Unknown command` miss spelling

* add default issues template to github workflow

* documentation presentation improvement
  * Add light/dark mode
  * Add dynamic horizontal size for content
  * Disable expand by default in navigation
  * Add navigation tab
  * Add navigation path
   
* connection to sonarqube for code quality

## 1.1.5 (2026-02-09)

* Quality correction / ci improvements **Fixed**
  * `noxfile.py`: Added a `docs` session to build the documentation. (Fixes #6)
  * `noxfile.py`: The `format` nox session now runs independently from the `lint` session. (Fixes #8)
  * `dqm_ml_job/outputwriter/parquet.py`: Ensured output directory is created if it does not exist, preventing crashes. (Fixes #22)  
  * `.github\ci.yml` : adjust security permissions and other code quality checks

* Repository organization changes :
  * Fixes : #28 : test moves to root of the workspace, and cover improved to 80%
  * fixes : #11 #12 : publication of mkdocs content document integrated

* Documentation :
  * First documentation structure proposed, to be upgraded with feedback, it integrate fixes for #9 and #10

* Conceptual change:
  * Notion of data selection introduced, and metrics are computed on a data selection, not a data loader.
  * delta metrics are compare between all dataselection available in the data selection.

* Configuration changes
  * parquet data loader  (fix : #27)
  * comparison of multiple data selection metrics fix : #25 and fix : #26
  * progression bar (optional) has been added to follow computation in the cli (fix : #24)

* Limitations not delivered in v1.1.5
  * Change of dml-ml-pipeline to dqm-ml-job in future release for consistency #29

## 1.1.4 (2025-12-18)

* github ci
* add changelog
* initiate release note and roadmap
* match of dqm-ml version number

## 0.0.5 (2025-12-17)

Version use to check compatibility with legacy dqm-ml, after this we will match for this repository the versions with dqm-ml
Version content :

* dqm-ml-core : API proposal for future generic V2 api to allow generic usage of API
* dqm-ml-images : beta version of feature computation for images in order to simplify computation on features computed
* dqm-ml-pytorch : beta implementation of 3 of existing domain gap metrics relying on pytorch
* dqm-ml-job : beta implementation of of metric computation cli from files, with grouping strategy (see roadmap)

This version allow use to generate metrics on welding uses case to demonstrate values of such an structural evolution