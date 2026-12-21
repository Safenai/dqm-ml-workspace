# Series Features

The `series_features` processor summarizes each channel of each Sample of a
[time Series](../configuration/data_selection.md#36-time-series) loader by a
few numbers: the statistics of its values, of its first and second
derivatives, and of its cumulative integral. Each Sample, a Window or a
whole Series, gets one value per channel and Feature, in one row of the
features output, which the Metrics then read as any column.

## Processor Information

- **Class**: `SeriesFeaturesProcessor`
- **Package**: `dqm-ml-encoders`
- **Type Name**: `series_features`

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
    - name: flight_summary
      type: series_features
      features: [statistics, derivatives, integral]   # the default: every group
```

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `features` | list of `statistics`, `derivatives`, `integral` | all three | The groups of Features to compute |
| `columns.input` | list[string] | every channel | The channels to read, by name or pattern (`*`, `?`, `[...]`). A pattern matches the channels of the loader and the list columns written by the processors before (the `<channel>_sin` of [Angle](angle.md), for example). Left empty, every channel of the loader |
| `columns.exclude` | list[string] | none | Channels removed from what `input` resolved |
| `columns.prefix`, `columns.suffix` | string | `""` | Wrap each output name: `<prefix><channel>_<feature><suffix>` |

`columns.rename` is accepted but does not change the output names.

## Features

Five statistics summarize each signal: `mean`, `std`, `min`, `max` and
`median`. `std` is the population standard deviation (divided by the number
of values, numpy's default `ddof=0`).

| Group | Signal summarized | Output columns |
|-------|-------------------|----------------|
| `statistics` | the values of the channel | `<channel>_mean`, `<channel>_std`, `<channel>_min`, `<channel>_max`, `<channel>_median` |
| `derivatives` | the first derivative | `<channel>_d1_mean`, …, `<channel>_d1_median` |
| | the second derivative | `<channel>_d2_mean`, …, `<channel>_d2_median` |
| `integral` | the cumulative integral | `<channel>_int_mean`, …, `<channel>_int_median` |

Every output is a float64 column. For each channel the columns come in the
order of the table.

- **Derivatives.** Forward differences divided by the constant step of the
  Series (the `<timestep_column>_step` column): for a Sample of `n` values
  `x`, the first derivative is `(x[k+1] - x[k]) / step`, `n - 1` values, and
  the second is the same difference of the first, `n - 2` values. The unit
  follows the timestep: per unit of the timestep column for numbers, per
  second for timestamps and durations.
- **Integral.** The cumulative integral by the trapezoid rule, from 0 at the
  first step: `n` values, the last one the total over the Sample. It is the
  inverse of the first derivative on regular steps, and is useful when a
  channel is a rate (a speed, a power, a flow): its last value, `int_max`
  for a positive rate, is then the distance, the energy or the volume over
  the Sample.

On a linear ramp `x = a + b t`, for example, the first derivative is `b`
everywhere, the second is 0, and the integral is `a t + b t² / 2`.

Speed and acceleration are not computed: the derivatives are per channel
(the velocity along each axis), and a speed combines several channels at
each step. Give a speed channel as input when it is needed; its first
derivative is then the change in speed. Other summaries of the derivative
(mean of its absolute value, number of direction changes) are computed
before DQM-ML and given as columns. The first and last values of a Sample
are not Features.

## Samples and checks

- **Windows and whole Series.** The Features are computed for every Sample
  of a batch at once, each on its own values only: nothing is mixed across
  Samples, and the results do not depend on how Samples fall into batches.
  Whole Series may have any length.
- **Short Samples.** The second derivative needs 3 steps. With the
  derivatives on and `sample: window`, a `read_window` below 3 stops the
  job at startup. With `sample: series`, a Series shorter than 3 steps stops
  the job, naming it: leave `derivatives` out of `features`, or leave such
  Series out before DQM-ML. Without the derivatives, a Series of one step
  has its statistics and an integral of 0.
- **Loaders without `series`.** The processor reads Samples of time Series
  only: a loader of the job without a `series` block stops it at startup.
- **Missing values.** The loader stops on a missing value in a channel, or
  leaves the Sample out with `missing_values: drop_sample`, before any
  Feature is computed: the Features never see one. Run
  [Completeness](completeness.md) on the step rows, in a separate job, to
  know how much is missing.
- **An input that is not a channel** (a scalar column named in
  `columns.input`) stops the job.

## Angles

A channel holding an angle (a heading, a wind direction) is misread at the
wrap: the mean of 359° and 1° is 180°, and its derivative jumps at north.
Give it to [Angle](angle.md) first, and read its sine and cosine here:

```yaml
features:
  processors:
    - name: heading_angle
      type: angle
      columns: {input: [heading]}
      unit: degrees
    - name: flight_summary
      type: series_features
      columns: {input: [altitude, speed, heading_sin, heading_cos]}
```

## Using the Features

The Features are scalar columns, one row per Sample: [Completeness](completeness.md),
[Representativeness](representativeness.md), [Diversity](diversity.md) and
[Distribution](distribution.md) read them by name or pattern, for example
`columns: {input: ["*_mean", "speed_d1_max"]}`. The channels themselves are
written to the features output as lists; leave them out with
`features.outputs.exclude` when only the Features are needed.

```yaml
metrics:
  processors:
    - name: complete
      type: completeness
      columns: {input: [altitude_mean, speed_int_max]}
```
