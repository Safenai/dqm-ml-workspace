"""Unit tests for the ProcessorRunner utility.

This module contains unit tests that verify the ProcessorRunner
correctly orchestrates metric computation on DataFrames.
"""

from unittest.mock import MagicMock

from dqm_ml_core.api.gap_processor import GapProcessor
from dqm_ml_core.api.metrics_processor import MetricsProcessor
from dqm_ml_core.utils.processor_runner import ProcessorRunner
import numpy as np
import pandas as pd
import pyarrow as pa
import pytest


def test_processor_runner_run_empty_df():
    """Test that ProcessorRunner returns empty dict for empty DataFrame."""
    runner = ProcessorRunner()
    df = pd.DataFrame(columns=["a", "b"])
    metrics = []
    result = runner.run(df, metrics)
    assert result == {}


def test_processor_runner_run_with_mock_metric(sample_dataframe):
    """Test that ProcessorRunner correctly runs metrics on DataFrame.

    Args:
        sample_dataframe: Pytest fixture providing a sample pandas DataFrame.
    """
    runner = ProcessorRunner()

    mock_metric = MagicMock(spec=MetricsProcessor)
    mock_metric.select_columns.return_value = {"feat1": pa.array([1, 1, 1])}
    mock_metric.compute_batch_metric.return_value = {"metric1": pa.array([10])}
    mock_metric.compute.return_value = {"final_metric1": 0.95}

    result = runner.run(sample_dataframe, [mock_metric])

    assert result == {"final_metric1": 0.95}
    mock_metric.select_columns.assert_called_once()
    mock_metric.compute_batch_metric.assert_called_once()
    mock_metric.compute.assert_called_once()


def test_processor_runner_overwrite_behavior(sample_dataframe):
    """Test that later metrics overwrite earlier ones when sharing keys.

    Args:
        sample_dataframe: Pytest fixture providing a sample pandas DataFrame.
    """
    runner = ProcessorRunner()

    metric1 = MagicMock(spec=MetricsProcessor)
    metric1.select_columns.return_value = {}
    metric1.compute_batch_metric.return_value = {"shared": pa.array([1])}
    metric1.compute.return_value = {}

    metric2 = MagicMock(spec=MetricsProcessor)
    metric2.select_columns.return_value = {}
    metric2.compute_batch_metric.return_value = {"shared": pa.array([2])}
    metric2.compute.return_value = {"final": 1}

    result = runner.run(sample_dataframe, [metric1, metric2])

    # Verify overwriting happened in the internal metrics_array
    last_call_args = metric2.compute.call_args[1]["batch_metrics"]
    assert len(last_call_args["shared"]) == 1
    assert last_call_args["shared"].to_pylist() == [2]

    # Verify the final result content
    assert result == {"final": 1}


def test_run_gap_with_mock_processor(sample_dataframe):
    """Test that run_gap correctly runs GapProcessor on two DataFrames."""
    runner = ProcessorRunner()

    mock_gap = MagicMock(spec=GapProcessor)
    mock_gap.select_features.return_value = {"emb": pa.array([1, 2, 3])}
    mock_gap.compute_batch_metric.return_value = {"stats": pa.array([10])}
    mock_gap.compute.return_value = {"source_stats": "val"}
    mock_gap.compute_delta.return_value = {"mmd_linear": pa.array([0.5])}

    result = runner.run_gap(sample_dataframe, sample_dataframe, mock_gap)

    assert "mmd_linear" in result
    assert "selection_source" in result
    assert "selection_target" in result
    assert mock_gap.select_features.call_count == 2
    assert mock_gap.compute_batch_metric.call_count == 2
    assert mock_gap.compute.call_count == 2
    mock_gap.compute_delta.assert_called_once()


def test_run_gap_empty_dataframes():
    """Test that run_gap returns empty dict for empty DataFrames."""
    runner = ProcessorRunner()
    mock_gap = MagicMock(spec=GapProcessor)

    empty_df = pd.DataFrame()
    result = runner.run_gap(empty_df, empty_df, mock_gap)

    assert result == {}
    mock_gap.select_features.assert_not_called()


def test_run_gap_with_features():
    """Test that run_gap runs feature processors before gap computation."""
    from dqm_ml_core.api.features_processor import FeaturesProcessor

    runner = ProcessorRunner()

    # Mock feature processor that adds an "embedding" column
    mock_feature = MagicMock(spec=FeaturesProcessor)
    mock_feature.compute_features.return_value = {
        "embedding": pa.FixedSizeListArray.from_arrays(pa.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]), 3)
    }

    # Mock gap processor
    mock_gap = MagicMock(spec=GapProcessor)
    mock_gap.select_features.return_value = {"embedding": pa.array([1, 2, 3])}
    mock_gap.compute_batch_metric.return_value = {"stats": pa.array([10])}
    mock_gap.compute.return_value = {"source_stats": "val"}
    mock_gap.compute_delta.return_value = {"mmd_linear": pa.array([0.5])}

    source_df = pd.DataFrame({"a": [1, 2]})
    target_df = pd.DataFrame({"a": [3, 4]})

    result = runner.run_gap(source_df, target_df, mock_gap, features=[mock_feature])

    # Verify feature processor was called for both DataFrames
    assert mock_feature.compute_features.call_count == 2

    # Verify gap processor still ran
    assert "mmd_linear" in result
    mock_gap.compute_delta.assert_called_once()


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_fixed_size_list_keeps_float_type(dtype: type) -> None:
    """A column of float32 (or float64) arrays becomes FixedSizeList of the same float type."""
    series = pd.Series([np.array([1.5, 2.0, 3.0], dtype=dtype), np.array([4.0, 5.0, 6.25], dtype=dtype)])
    arr = ProcessorRunner._try_fixed_size_list(series)
    assert arr is not None
    assert arr.type == pa.list_(pa.from_numpy_dtype(dtype), 3)
    assert arr.to_pylist() == [[1.5, 2.0, 3.0], [4.0, 5.0, 6.25]]


def test_fixed_size_list_integers_become_float64() -> None:
    """A column of integer arrays becomes FixedSizeList<float64> (unchanged behaviour)."""
    series = pd.Series([np.array([1, 2], dtype=np.int64), np.array([3, 4], dtype=np.int64)])
    arr = ProcessorRunner._try_fixed_size_list(series)
    assert arr is not None
    assert arr.type == pa.list_(pa.float64(), 2)
    assert arr.to_pylist() == [[1.0, 2.0], [3.0, 4.0]]


def test_df_to_record_batch_preserves_scalar_columns() -> None:
    """Scalar DataFrame columns survive the conversion unchanged."""
    df = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})

    batch = ProcessorRunner._df_to_record_batch(df)

    assert batch.schema.names == ["a", "b"]
    assert batch.column("a").to_pylist() == [1, 2]
    assert batch.column("b").to_pylist() == ["x", "y"]


def test_df_to_record_batch_converts_uniform_embeddings() -> None:
    """A column of uniform-size numpy arrays becomes a FixedSizeListArray."""
    df = pd.DataFrame({"emb": [np.array([1.0, 2.0]), np.array([3.0, 4.0])]})

    batch = ProcessorRunner._df_to_record_batch(df)

    array = batch.column("emb")
    assert isinstance(array, pa.FixedSizeListArray)
    assert array.type.list_size == 2
    assert array.to_pylist() == [[1.0, 2.0], [3.0, 4.0]]


@pytest.mark.parametrize(
    "series",
    [
        pd.Series([1, 2]),
        pd.Series([], dtype=object),
        pd.Series([1, 2], dtype=object),
        pd.Series([np.array([1.0, 2.0]), np.array([1.0, 2.0, 3.0])]),
    ],
    ids=["scalar", "empty", "object_non_array", "ragged"],
)
def test_fixed_size_list_rejects_non_uniform_columns(series: pd.Series) -> None:
    """Scalar, empty, non-array and ragged columns are not treated as embeddings."""
    assert ProcessorRunner._try_fixed_size_list(series) is None


def test_compute_features_returns_original_when_empty() -> None:
    """Without features processors, the DataFrame comes back unchanged."""
    runner = ProcessorRunner()
    df = pd.DataFrame({"a": [1, 2]})

    result = runner._compute_features(df, [])

    pd.testing.assert_frame_equal(result, df)
