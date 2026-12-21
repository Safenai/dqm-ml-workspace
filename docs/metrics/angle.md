# Angle

The `angle` transform writes the **sine** and the **cosine** of columns
holding angles: a heading, a wind direction, a bearing, or any value that
wraps around, such as an hour of day turned into an angle.

An angle read as a plain number is misread at the wrap: 359° and 1° are 2°
apart, but as numbers they are 358 apart and their mean is 180°, the
opposite direction. The sine and the cosine place each angle on the unit
circle, where 359° and 1° get close values: (−0.017, 1.000) and
(0.017, 1.000). Their mean points north.

## Processor Information

- **Class**: `AngleProcessor`
- **Package**: `dqm-ml-encoders`
- **Type Name**: `angle`

## Configuration

```yaml
features:
  processors:
    - name: heading_angle
      type: angle
      columns:
        input: [heading, "wind_*"]   # numeric columns, by name or pattern
      unit: degrees                  # required: degrees or radians
```

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `columns.input` | list[string] | — (required) | The numeric columns (integer or float) holding angles, by name or pattern (`*`, `?`, `[...]`) |
| `columns.exclude` | list[string] | none | Columns removed from what `input` resolved |
| `columns.prefix`, `columns.suffix` | string | `""` | Wrap each output name: `<prefix><column>_sin<suffix>` |
| `unit` | `degrees` or `radians` | — (required) | The unit of the input angles |

`unit` has no default: degrees read as radians (or the reverse) give other
values without any error. `columns.rename` is accepted but does not change
the output names.

## Output

| Column | Type | Description |
|--------|------|-------------|
| `<column>_sin` | float64 | The sine of the angle, in [−1, 1] |
| `<column>_cos` | float64 | The cosine of the angle, in [−1, 1] |

Two columns per input column, written in the features output next to the
input columns. A null angle gives a null sine and a null cosine, counted by
[Completeness](completeness.md) like any missing value; NaN stays NaN, and
an infinite angle gives NaN. A column that is not numeric stops the job.

## Using the two columns

- **Histograms** ([Representativeness](representativeness.md),
  [Distribution](distribution.md)): read the angle itself, not its sine or
  cosine. The sine or the cosine alone of a uniform angle has a U-shaped
  distribution, piled up near −1 and 1, which hides the shape of the
  angles. A histogram of the angle spans the full turn (0° to 360°, for
  example) and has no wrap problem.
- **Distances** ([Domain Gap](domain_gap.md)): use the two columns
  together, never one alone: the sine alone does not tell 30° from 150°.
  The Domain Gap reads one Embedding column: stack the two columns into one
  with a [PCA](pca.md) whose components are the identity, then give that
  column to the Domain Gap:

```yaml
features:
  processors:
    - name: heading_angle
      type: angle
      columns: {input: [heading]}
      unit: degrees
    - name: heading_vector
      type: pca
      columns: {input: [heading_sin, heading_cos]}
      encoder:
        mean: [0.0, 0.0]
        components: [[1.0, 0.0], [0.0, 1.0]]
gap:
  processors:
    - name: heading_gap
      type: domain_gap
      columns: {input: [heading_vector]}
      distance: {metric: mmd_linear}
```

- **Turn rate**: the derivative of the sine and the cosine is not a turn
  rate. A turn rate is the derivative of the angle unwrapped (without the
  jump at 360°): compute it before DQM-ML and give it as a column.
