"""The ``use_series`` hook: metrics processors leave the channel columns of a series selection out."""

from dqm_ml_core.metrics.completeness import CompletenessProcessor
from dqm_ml_core.models.dataloaders import SeriesConfig

SERIES = SeriesConfig(series_id_column="sid", timestep_column="t", channels=["x", "y"], read_window=4, sample="window")


def test_metrics_skip_channels_on_series_only() -> None:
    """On a series selection the channels are left out; on a row selection they are read again."""
    proc = CompletenessProcessor(name="complete", config={"columns": {"input": ["*"]}})
    available = ["sid", "x", "y", "kind"]

    proc.use_series(SERIES)
    on_series = proc.resolve_input(available)
    proc.use_series(None)
    on_rows = proc.resolve_input(available)

    assert on_series == ["sid", "kind"]
    assert on_rows == available
