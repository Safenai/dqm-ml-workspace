"""Unit tests for runtime error handling policies.

Tests that verify ``on_missing_column`` and ``max_failure_rate`` are
consumed at runtime by the processors. The image policies are tested in
``tests/unit/images/test_image_error_policies.py``.
"""

import logging

from dqm_ml_core.api.metrics_processor import MetricsProcessor
from dqm_ml_core.models.global_ import ErrorsConfig, TabularErrorsConfig
import pyarrow as pa
import pytest

# --- on_missing_column (TabularErrorsConfig) ---


class TestOnMissingColumn:
    """Tests for on_missing_column: fail_fast (raises KeyError) and silent_fail (logs warning, skips column)."""

    def test_fail_fast_raises_key_error(self) -> None:
        """Verify fail_fast raises KeyError for missing column."""
        proc = MetricsProcessor(name="test", config={"columns": {"input": ["missing"]}})
        proc.errors_config = ErrorsConfig(
            tabular=TabularErrorsConfig(on_missing_column="fail_fast"),
        )
        batch = pa.RecordBatch.from_arrays([pa.array([1, 2])], names=["a"])

        with pytest.raises(KeyError, match="'missing' not found"):
            proc.select_columns(batch, {})

    def test_silent_fail_logs_and_skips(self, caplog: pytest.LogCaptureFixture) -> None:
        """Verify silent_fail logs warning and skips missing column.

        Args:
            caplog: Pytest fixture to capture log output.
        """
        proc = MetricsProcessor(name="test", config={"columns": {"input": ["a", "missing"]}})
        proc.errors_config = ErrorsConfig(
            tabular=TabularErrorsConfig(on_missing_column="silent_fail"),
        )
        batch = pa.RecordBatch.from_arrays([pa.array([1, 2])], names=["a"])

        with caplog.at_level(logging.WARNING):
            features = proc.select_columns(batch, {})

        assert "a" in features
        assert "missing" not in features
        assert "column 'missing' not found in batch" in caplog.text


# --- max_failure_rate (ErrorsConfig) ---


class TestMaxFailureRate:
    """Tests for max_failure_rate: exceeded threshold (raises RuntimeError) and zero tolerance (any failure raises)."""

    def test_exceeded_raises_runtime_error(self) -> None:
        """Verify exceeded failure rate raises RuntimeError."""
        proc = MetricsProcessor(name="test", config={})
        proc.errors_config = ErrorsConfig(max_failure_rate=0.05)
        proc._failure_count = 6
        proc._total_count = 100

        with pytest.raises(RuntimeError, match="exceeds max"):
            proc._check_failure_rate()

    def test_zero_tolerance_any_failure_raises(self) -> None:
        """Verify zero tolerance raises RuntimeError on any failure."""
        proc = MetricsProcessor(name="test", config={})
        proc.errors_config = ErrorsConfig(max_failure_rate=0.0)
        proc._failure_count = 1
        proc._total_count = 1

        with pytest.raises(RuntimeError, match="exceeds max"):
            proc._check_failure_rate()
