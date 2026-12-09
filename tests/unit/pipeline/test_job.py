"""Unit tests for the DatasetJob pipeline orchestration.

This module contains tests for the DatasetJob class internal methods including
interface routing, topological sorting, type conversion, memory parsing,
dataloader column injection, dependency graph building, debug logging,
processor column analysis, path prefix injection, and feature flushing.
"""

import logging
from unittest.mock import MagicMock

from dqm_ml_core.api.features_processor import FeaturesProcessor
from dqm_ml_core.api.gap_processor import GapProcessor
from dqm_ml_core.api.metrics_processor import MetricsProcessor
from dqm_ml_core.api.processor import Processor
from dqm_ml_job.job import DatasetJob
import numpy as np
import pyarrow as pa
import pytest


class TestGetInterfaceForProcessor:
    """Tests for _get_interface_for_processor method."""

    def test_known_features(self):
        """Verify feature processors map to 'features' interface."""
        mock_proc = MagicMock(spec=FeaturesProcessor)
        assert DatasetJob._get_interface_for_processor(mock_proc) == "features"

    def test_known_metrics(self):
        """Verify metric processors map to 'metrics' interface."""
        mock_proc = MagicMock(spec=MetricsProcessor)
        assert DatasetJob._get_interface_for_processor(mock_proc) == "metrics"

    def test_known_gap(self):
        """Verify gap processors map to 'gap' interface."""
        mock_proc = MagicMock(spec=GapProcessor)
        assert DatasetJob._get_interface_for_processor(mock_proc) == "gap"

    def test_unknown(self):
        """Verify unknown processor returns None."""
        mock_proc = MagicMock(spec=Processor)
        assert DatasetJob._get_interface_for_processor(mock_proc) is None


class TestTopologicalSort:
    """Tests for _topological_sort method."""

    def test_single_processor(self):
        """Verify single processor returns as-is."""
        mock = MagicMock()
        ordered = DatasetJob._topological_sort([mock], [set()])
        assert ordered == [mock]

    def test_no_dependencies(self):
        """Verify processors with no dependencies maintain order."""
        m1, m2 = MagicMock(), MagicMock()
        ordered = DatasetJob._topological_sort([m1, m2], [set(), set()])
        assert ordered == [m1, m2]

    def test_circular_uses_min_remaining(self):
        """Verify circular dependency falls back to min remaining strategy."""
        m1, m2 = MagicMock(), MagicMock()
        dep_on = [{1}, {0}]  # circular
        ordered = DatasetJob._topological_sort([m1, m2], dep_on)
        assert len(ordered) == 2


class TestToPaArray:
    """Tests for _to_pa_array static method."""

    def test_int(self):
        """Verify integer converts to float64 array."""
        result = DatasetJob._to_pa_array(42, "metric")
        assert result.type == pa.float64()
        assert result.to_pylist() == [42.0]

    def test_float(self):
        """Verify float converts to array."""
        result = DatasetJob._to_pa_array(3.14, "metric")
        assert result.to_pylist() == [3.14]

    def test_str(self):
        """Verify string converts to array."""
        result = DatasetJob._to_pa_array("hello", "metric")
        assert result.to_pylist() == ["hello"]

    def test_ndarray(self):
        """Verify numpy array converts to list array."""
        result = DatasetJob._to_pa_array(np.array([1, 2, 3]), "metric")
        assert result.to_pylist() == [[1, 2, 3]]

    def test_pa_array(self):
        """Verify PyArrow array passes through unchanged."""
        arr = pa.array([1.0, 2.0])
        result = DatasetJob._to_pa_array(arr, "metric")
        assert result == arr

    def test_unsupported_type(self):
        """Verify unsupported type raises TypeError."""
        with pytest.raises(TypeError, match="Unsupported delta metric type"):
            DatasetJob._to_pa_array({"a": 1}, "metric")


class TestParseMemoryString:
    """Tests for _parse_memory_string method."""

    def test_gb(self):
        """Verify GB suffix parses correctly."""
        job = DatasetJob(dataloaders={})
        assert job._parse_memory_string("2GB") == 2 * 1024 * 1024 * 1024

    def test_mb(self):
        """Verify MB suffix parses correctly."""
        job = DatasetJob(dataloaders={})
        assert job._parse_memory_string("500MB") == 500 * 1024 * 1024

    def test_kb(self):
        """Verify KB suffix parses correctly."""
        job = DatasetJob(dataloaders={})
        assert job._parse_memory_string("128KB") == 128 * 1024

    def test_bytes(self):
        """Verify B suffix parses correctly."""
        job = DatasetJob(dataloaders={})
        assert job._parse_memory_string("1024B") == 1024

    def test_raw_bytes(self):
        """Verify raw number parses as bytes."""
        job = DatasetJob(dataloaders={})
        assert job._parse_memory_string("4096") == 4096

    def test_lowercase(self):
        """Verify case-insensitive parsing."""
        job = DatasetJob(dataloaders={})
        assert job._parse_memory_string("1gb") == 1024 * 1024 * 1024


class TestInjectSelectionColumn:
    """Tests for _inject_selection_column method."""

    def test_no_features_output(self):
        """Verify no column added when features_output is None."""
        job = DatasetJob(dataloaders={})
        features = {"col1": pa.array([1, 2])}
        job._inject_selection_column("selection", features)
        assert "selection" not in features

    def test_add_dataloader_column_empty_features(self):
        """Verify no column added when features dict is empty."""
        writer = MagicMock()
        job = DatasetJob(dataloaders={}, features_output=writer)
        features = {}
        job._inject_selection_column("selection", features)
        assert features == {}

    def test_add_dataloader_column_success(self):
        """Verify dataloader column added with correct values."""
        writer = MagicMock()
        job = DatasetJob(dataloaders={}, features_output=writer)
        features = {"col1": pa.array([1, 2])}
        job._inject_selection_column("selection", features)
        assert "selection" in features
        assert features["selection"].to_pylist() == ["selection", "selection"]


class TestBuildDependencyGraph:
    """Tests for _build_dependency_graph method."""

    def test_no_processors(self):
        """Verify empty processor list returns empty dependency graph."""
        dep_on = DatasetJob._build_dependency_graph([])
        assert dep_on == []

    def test_no_generated_columns(self):
        """Verify processor with no generated features has no dependencies."""
        mock_proc = MagicMock()
        mock_proc.generated_features.return_value = []
        dep_on = DatasetJob._build_dependency_graph([mock_proc])
        assert dep_on == [set()]


class TestRegisterGeneratedColumns:
    """Tests for _register_generated_columns method."""

    def test_no_processors(self):
        """Verify empty processor list returns empty dict."""
        result = DatasetJob._register_generated_columns([])
        assert result == {}

    def test_with_generated_features(self):
        """Verify generated features mapped to processor index."""
        mock_proc = MagicMock()
        mock_proc.generated_features.return_value = ["feat1", "feat2"]
        result = DatasetJob._register_generated_columns([mock_proc])
        assert result["feat1"] == {0}
        assert result["feat2"] == {0}


class TestDebugLogging:
    """Tests for debug logging in metric computation methods."""

    def test_compute_selection_metrics_debug_logging(self, caplog) -> None:
        """Verify debug logging includes metric names and available metrics.

        Args:
            caplog: Pytest fixture to capture log output.
        """
        job = DatasetJob(dataloaders={})
        mock_metric = MagicMock()
        mock_metric.__class__.__name__ = "MockMetric"
        mock_metric.compute.return_value = {"mock": pa.array([1.0])}
        with caplog.at_level(logging.DEBUG):
            job._compute_selection_metrics("sel1", {}, [mock_metric])
        assert "Metric computation" in caplog.text
        assert "Available metrics" in caplog.text

    def test_process_batch_debug_logging(self, caplog) -> None:
        """Verify debug logging for batch processing shows metrics and features.

        Args:
            caplog: Pytest fixture to capture log output.
        """
        mock_metric = MagicMock(spec=MetricsProcessor)
        mock_metric.name = "test_metric"
        mock_metric.select_columns.return_value = {"feat": pa.array([1.0])}
        mock_metric.compute_batch_metric.return_value = {"bm": pa.array([1.0])}
        batch = pa.RecordBatch.from_pydict({"col": pa.array([1.0])})
        with caplog.at_level(logging.DEBUG):
            DatasetJob(dataloaders={})._process_batch(batch, [mock_metric], [mock_metric], [])
        assert "Available batch_metrics" in caplog.text
        assert "features" in caplog.text


class TestAnalyzeProcessorColumns:
    """Tests for _analyze_processor_columns method."""

    def test_wildcard_columns_resets_needed_input(self):
        """Verify wildcard column resets needed_input_columns to empty."""
        mock_metric = MagicMock(spec=MetricsProcessor)
        mock_metric.needed_columns.return_value = ["*"]
        mock_metric.generated_metrics.return_value = []
        job = DatasetJob(
            dataloaders={},
            metrics_processors={"mock": mock_metric},
        )
        job._analyze_processor_columns()
        assert job.needed_input_columns == []


class TestMaybeFlushFeatures:
    """Tests for _maybe_flush_features method."""

    def test_flush_when_threshold_exceeded(self):
        """Verify flush occurs when feature array size exceeds threshold."""
        writer = MagicMock()
        job = DatasetJob(dataloaders={}, features_output=writer)
        features_accumulator = {"col1": [pa.array([1.0]), pa.array([2.0])]}
        result = job._maybe_flush_features(
            "sel1",
            features_accumulator,
            feature_array_size=100,
            part_index=0,
            memory_threshold=50,
        )
        assert result == 1
        assert features_accumulator == {}

    def test_no_flush_when_threshold_not_exceeded(self):
        """Verify no flush when feature array size is below threshold."""
        job = DatasetJob(dataloaders={})
        features_accumulator = {"col1": [pa.array([1.0])]}
        result = job._maybe_flush_features(
            "sel1",
            features_accumulator,
            feature_array_size=10,
            part_index=0,
            memory_threshold=100,
        )
        assert result == 0
        assert "col1" in features_accumulator


class TestComputeDeltaMetricsPairs:
    """The resolved selection pairs drive the delta rows of _compute_delta_metrics."""

    _SELECTIONS = ["gapsrc_a", "gapsrc_b", "gapsrc_c"]
    _METRICS = {name: {"gap_mock": {"m": 1.0}} for name in _SELECTIONS}

    def _make_processor(self):
        """Return a mock gap processor producing a single delta metric."""
        proc = MagicMock(spec=GapProcessor)
        proc.name = "gap_mock"
        proc.compute_delta.return_value = {"mmd": 0.5}
        return proc

    def test_no_pairs_computes_all_combinations(self):
        """Without resolved pairs, every unique pair is computed (C(3,2) = 3)."""
        job = DatasetJob(dataloaders={})
        table = job._compute_delta_metrics([self._make_processor()], self._METRICS)
        assert table.num_rows == 3

    def test_pairs_restrict_rows(self):
        """Only the given pair gets a delta row, with its source and target."""
        job = DatasetJob(dataloaders={})
        table = job._compute_delta_metrics([self._make_processor()], self._METRICS, [("gapsrc_a", "gapsrc_c")])
        row = table.to_pydict()
        assert row["selection_source"] == ["gapsrc_a"]
        assert row["selection_target"] == ["gapsrc_c"]


class TestProcessorIsolation:
    """Tests for per-processor namespaced metric accumulation (processor isolation)."""

    def test_process_batch_namespaces_metrics_per_processor(self):
        """Verify batch metrics are keyed by processor name, never merged."""
        mock_metric = MagicMock(spec=MetricsProcessor)
        mock_metric.name = "metrics_a"
        mock_metric.select_columns.return_value = {}
        mock_metric.compute_batch_metric.return_value = {"count": pa.array([1])}
        mock_gap = MagicMock(spec=GapProcessor)
        mock_gap.name = "gap_b"
        mock_gap.select_features.return_value = {}
        mock_gap.compute_batch_metric.return_value = {"count": pa.array([2])}
        batch = pa.RecordBatch.from_pydict({"col": pa.array([1.0])})

        _, batch_metrics = DatasetJob(dataloaders={})._process_batch(
            batch, [mock_metric, mock_gap], [mock_metric], [mock_gap]
        )

        assert set(batch_metrics) == {"metrics_a", "gap_b"}
        assert batch_metrics["metrics_a"]["count"].to_pylist() == [1]
        assert batch_metrics["gap_b"]["count"].to_pylist() == [2]

    def test_compute_selection_metrics_passes_own_subtree(self):
        """Verify each processor's compute() receives only its own subtree."""
        job = DatasetJob(dataloaders={})
        mock_metric = MagicMock(spec=MetricsProcessor)
        mock_metric.name = "metrics_a"
        mock_metric.compute.return_value = {"score": 1.0}
        batches_metrics = {"metrics_a": {"count": pa.array([1])}, "gap_b": {"count": pa.array([2])}}
        subtree = batches_metrics["metrics_a"]

        out = job._compute_selection_metrics("sel1", batches_metrics, [mock_metric])

        assert mock_metric.compute.call_args.kwargs["batch_metrics"] is subtree
        assert out == {"metrics_a": {"score": 1.0}}

    def test_build_pair_tables_passes_own_subtree_and_prefixes_columns(self):
        """Verify delta subtrees and processor-name prefixes with two gap processors."""
        job = DatasetJob(dataloaders={})
        gap_a, gap_b = MagicMock(spec=GapProcessor), MagicMock(spec=GapProcessor)
        gap_a.name = "gap_a"
        gap_a.compute_delta.return_value = {"mmd": 0.1}
        gap_b.name = "gap_b"
        gap_b.compute_delta.return_value = {"mmd": 0.2}
        src = {"gap_a": {"s": 1}, "gap_b": {"s": 2}}
        tgt = {"gap_a": {"s": 3}, "gap_b": {"s": 4}}

        tables = job._build_pair_tables("src", "tgt", src, tgt, [gap_a, gap_b])

        gap_a.compute_delta.assert_called_once_with({"s": 1}, {"s": 3})
        gap_b.compute_delta.assert_called_once_with({"s": 2}, {"s": 4})
        assert "gap_a_mmd" in tables[0].column_names
        assert "gap_b_mmd" in tables[1].column_names
        assert "mmd" not in tables[0].column_names
        assert "mmd" not in tables[1].column_names

    def test_build_pair_tables_single_processor_keeps_column_names(self):
        """Verify single-processor configs keep today's unprefixed columns."""
        job = DatasetJob(dataloaders={})
        gap_a = MagicMock(spec=GapProcessor)
        gap_a.name = "gap_a"
        gap_a.compute_delta.return_value = {"mmd": 0.1}

        tables = job._build_pair_tables("src", "tgt", {"gap_a": {"s": 1}}, {"gap_a": {"s": 3}}, [gap_a])

        assert "mmd" in tables[0].column_names
        assert "gap_a_mmd" not in tables[0].column_names


class TestConfigTimeValidation:
    """Tests for the config-time uniqueness checks in DatasetJob.__init__."""

    @staticmethod
    def _mock_metrics_processor() -> MagicMock:
        mock = MagicMock(spec=MetricsProcessor)
        mock.needed_columns.return_value = []
        mock.generated_metrics.return_value = []
        return mock

    def test_duplicate_processor_names_across_sections_raise(self):
        """Verify a name reused across two sections fails with guidance."""
        mock = self._mock_metrics_processor()
        with pytest.raises(ValueError, match="used in both the 'metrics' and 'gap' sections"):
            DatasetJob(dataloaders={}, metrics_processors={"dup": mock}, gap_processors={"dup": mock})

    def test_duplicate_generated_columns_raise(self):
        """Verify two features processors emitting one column fail with guidance."""
        fuse_a = MagicMock(spec=FeaturesProcessor)
        fuse_a.needed_columns.return_value = []
        fuse_a.generated_features.return_value = ["emb"]
        fuse_a.generated_columns.return_value = ["emb"]
        fuse_b = MagicMock(spec=FeaturesProcessor)
        fuse_b.needed_columns.return_value = []
        fuse_b.generated_features.return_value = ["emb"]
        fuse_b.generated_columns.return_value = ["emb"]

        with pytest.raises(ValueError, match="'fuse_a' and 'fuse_b' both generate the column 'emb'"):
            DatasetJob(dataloaders={}, features_processors={"fuse_a": fuse_a, "fuse_b": fuse_b})


class TestInjectCompute:
    """The job hands the compute settings to every processor."""

    def test_threads_seed_and_device_reach_the_processors(self):
        """compute.threads, seed and device are set on each processor."""
        mock_metric = MagicMock(spec=MetricsProcessor)
        mock_metric.needed_columns.return_value = []
        mock_metric.generated_metrics.return_value = []
        DatasetJob(
            dataloaders={},
            metrics_processors={"mock": mock_metric},
            threads=7,
            compute_seed=3,
            compute_device="cpu",
        )
        assert mock_metric.compute_threads == 7
        assert mock_metric.compute_seed == 3
        assert mock_metric.compute_device == "cpu"

    def test_processor_default_is_one_thread(self):
        """A processor built outside a job computes on one thread."""
        assert Processor("p", {}).compute_threads == 1
