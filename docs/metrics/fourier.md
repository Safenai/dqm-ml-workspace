# Fourier

The `fourier` encoder describes the rhythms of each Sample of a
[time Series](../configuration/data_selection.md#36-time-series) loader:
which frequencies each channel holds, and how strong they are. It writes one
vector per Sample, an Embedding, that the [Domain Gap](domain_gap.md) reads
to compare the rhythms of two datasets: a sensor that vibrates at a new
frequency, a process that runs faster, a periodic pattern that fades.

## Processor Information

- **Class**: `FourierProcessor`
- **Package**: `dqm-ml-encoders`
- **Type Name**: `fourier`

## Configuration

```yaml
dataloaders:
  loaders:
    - name: flights
      type: parquet
      path: "data/flights/*.parquet"
      series:
        series_id_column: flight_id
        timestep_column: t
        channels: [altitude, speed]
        read_window: 64
        sample: window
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

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `columns.input` | list[string] | every channel | The channels to read, by name or pattern (`*`, `?`, `[...]`), in this order. A pattern matches the channels of the loader and the list columns written by the processors before (the `<channel>_sin` of [Angle](angle.md), for example). Left empty, every channel of the loader |
| `detrend` | `constant`, `none` | `constant` | `constant` takes the mean of each channel out of each Sample before the transform |
| `taper` | `hann`, `none` | `hann` | `hann` multiplies each Sample by a Hann window before the transform |
| `values` | `magnitude`, `log_power` | `magnitude` | What each kept coefficient gives: its amplitude, or `ln(1 + amplitude²)` |
| `keep.first` | int ≥ 1 | 16 | The number of coefficients kept per channel, from the lowest frequency up, coefficient 0 left out; at most W/2 for Samples of W steps |

As every encoder, `fourier` writes one column named after the processor and
rejects `columns.exclude`, `prefix` and `suffix`.

## What it computes

For each Sample of W steps and each channel:

1. **Detrend** (`detrend: constant`): the channel minus its mean over the Sample.
2. **Taper** (`taper: hann`): the values multiplied by a Hann window, 0 at
   the edges of the Sample and 1 in its middle.
3. **Transform**: the discrete Fourier transform of the real values along
   the steps (`scipy.fft.rfft`). Coefficient `i` is the rhythm of `i` cycles
   per Sample, the frequency `i / (W × step)`: with Windows of 64 steps every
   0.5 s, coefficient 1 is one cycle in 32 s, coefficient 16 one cycle in 2 s.
4. **Keep**: coefficients 1 to k, with k = `keep.first`, at most W/2.
   Coefficient 0 is the mean of the Sample: it is left out, because the mean
   is already a Feature ([Series Features](series_features.md)).
5. **Values**: the magnitude of each coefficient, scaled so that a sine of
   amplitude A that fits a whole number of cycles in the Sample gives A on
   its coefficient (in the unit of the channel). With `values: log_power`,
   `ln(1 + magnitude²)`.

The output column is a `FixedSizeList<float32>` of width k × C for C
channels, **channel-major**: the k values of the first channel of
`columns.input`, then the k values of the next. With the configuration
above, positions 0 to 15 are the altitude, 16 to 31 the speed.

When `keep.first` is above W/2, k is W/2 and the job logs one warning: the
transform of W values holds no higher frequency.

## Why these choices

- **Magnitudes.** The complex coefficients also hold the phase: where in the
  Sample each rhythm starts. Two Windows cut from the same steady vibration
  at different moments have different phases and the same magnitudes. The
  magnitudes compare which rhythms are present and how strong they are,
  wherever they occur in the Sample, which is what a gap between datasets
  is after.
- **Hann taper.** The transform treats the Sample as one period of an endless
  signal. A rhythm that does not fit a whole number of cycles in the Sample
  then jumps at the joint, and its energy leaks into every coefficient.
  Bringing the edges to 0 keeps the leak close to the true frequency: a sine
  falling between two coefficients shows on those two and their neighbors,
  not across the spectrum. The price is a wider peak: a sine that fits
  exactly shows half its amplitude on the two neighboring coefficients.
  With `taper: none` the peak is sharp only for such sines.
- **Constant detrend.** The level of a channel (an altitude of 3000 m)
  belongs to coefficient 0, left out; but once tapered, the level would
  leak into coefficient 1 and hide the slow rhythms. Taking the mean out
  first keeps the level out of the Embedding. A slow drift inside the
  Sample (a climb) stays in the low coefficients: it is a rhythm slower
  than the Sample.
- **The first k coefficients.** The low frequencies hold most of the energy
  of usual signals, and a small width keeps the Domain Gap metrics fast and
  stable ([FID](domain_gap.md) needs many more Samples than dimensions).
  Raise `keep.first` when the rhythms of interest are fast: the fastest a
  Sample holds, one cycle every 2 steps, is coefficient W/2.
- **`log_power`.** Magnitudes let the strongest rhythm dominate a distance.
  The log compresses the large values, so that weak rhythms count too; it
  is also closer to a Gaussian, which the `fid` metric assumes.

The level and the scale of each channel still weigh on the magnitudes: a
channel twice as large has magnitudes twice as large. To compare shapes
only, standardize each Sample before DQM-ML.

## One width: the Samples it reads

Coefficient `i` means `i / (W × step)` cycles per time unit: the same
position of the Embedding is the same frequency only for Samples of one
width W and one step. The encoder therefore checks:

- **Windows** (`sample: window`): every Sample has `read_window` steps.
- **Whole Series** (`sample: series`) are accepted only when every Series
  has the same length; Series of other lengths stop the job, naming two
  of them. Read them in Windows (`sample: window`), or resample them to one
  length before DQM-ML.
- **One step.** Series with different steps stop the job, naming two of
  them: resample them to one step before DQM-ML.
- **Across selections.** The encoder keeps the width, the step and the
  channels of the first Samples it encodes, for the whole job: a later
  selection with another `read_window`, step or channel list stops the job,
  naming the Series and the selection of both. Read every dataset compared
  with the same `series` settings.

Other checks:

- **Short Samples.** A whole Series of 1 step has no rhythm: it stops the
  job, naming it.
- **Missing values.** The loader stops on a missing value in a channel, or
  leaves the Sample out with `missing_values: drop_sample`, before the
  encoder; a missing or infinite value that still reaches it (an infinite
  angle given to [Angle](angle.md)) stops the job, naming the Series. Fill
  the missing data before DQM-ML; run [Completeness](completeness.md) on the
  step rows, in a separate job, to know how much is missing.
- **Loaders without `series`** stop the job at startup.

## Use with the Domain Gap

The Embedding is read by [Domain Gap](domain_gap.md) as any other: compare
the rhythms of two splits, two periods or two sites.

```yaml
features:
  processors:
    - name: heading_angle
      type: angle
      columns: {input: [heading]}
      unit: degrees
    - name: spectrum
      type: fourier
      columns: {input: [altitude, speed, heading_sin, heading_cos]}
      keep: {first: 8}
gap:
  processors:
    - name: spectrum_gap
      type: domain_gap
      columns: {input: [spectrum]}
      distance: {metric: mmd_linear}
```

All metrics apply as on any vector. `mmd_linear` compares the mean
spectra; `mmd_rbf` the whole spread of spectra; `fid` assumes Gaussian
Embeddings, closer with `values: log_power`, and needs many more Samples
than the width k × C. An angle (a heading) goes through [Angle](angle.md)
first: its raw values jump at 360°, which the transform would read as a
fast rhythm.

"Fourier features" in forecasting libraries are a different thing: sines
and cosines of the timestamp for chosen seasonal periods, not the spectrum
of the values.
