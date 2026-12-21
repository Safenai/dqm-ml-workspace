# Getting Started Fixtures

This directory contains example files used in the quickstart guide.

## Files

| File | Description |
|------|-------------|
| `data.csv` | Sample CSV data with missing values (nulls) for completeness testing |
| `config.yaml` | Configuration file for completeness metric |
| `README.md` | This file |

## Usage

These files are referenced in `docs/quickstart.md` for users to copy and try locally.

### Quick Test

```bash
# config.yaml reads data.csv from the current directory
cd examples/getting_started
dqm-ml process -p config.yaml
```

> Configuration file: [`config.yaml`](config.yaml)

### Data Description

The `data.csv` file contains:
- `id`: row identifier (the loader's `id_column`)
- `name`: String column with 1 null value (row 3)
- `age`: Numeric column with 1 null value (Diana)
- `score`: Numeric column with no null value

Expected completeness result: 0.75 for `name` and `age`, 1.0 for `score`, about 0.83 overall (10 out of 12 values present)

## Adding More Examples

To add new examples:
1. Add data files (CSV, Parquet, etc.)
2. Add corresponding YAML config files
3. Update documentation in `docs/quickstart.md`