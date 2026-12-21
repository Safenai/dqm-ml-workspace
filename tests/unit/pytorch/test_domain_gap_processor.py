"""Unit tests for the DomainGapProcessor and MMD kernel functions.

This module contains tests for the PyTorch-based domain gap metric processor,
including MMD kernel functions (RBF, polynomial), constructor validation,
feature/batch/delta computation, device resolution, embedding pattern resolution,
per-dimension CMD, and extreme value handling for numerical stability.
"""

import logging
import tempfile

from dqm_ml_pytorch.domain_gap import DomainGapProcessor, _mmd_poly, _mmd_rbf
import numpy as np
import pyarrow as pa
import pytest
from tests.utils.seeds import get_test_seed


def _fsl(values: list[list[float]], width: int, value_type: pa.DataType | None = None) -> pa.Array:
    """Build a FixedSizeListArray from row lists of the given value type."""
    if value_type is None:
        value_type = pa.float64()
    flat = [value for row in values for value in row]
    return pa.FixedSizeListArray.from_arrays(pa.array(flat, type=value_type), type=pa.list_(value_type, width))


def _matrix_fsl(mat: np.ndarray) -> pa.FixedSizeListArray:
    """Build a float64 FixedSizeListArray from an (N, D) matrix."""
    return pa.FixedSizeListArray.from_arrays(pa.array(mat.reshape(-1), type=pa.float64()), mat.shape[1])


def _cmd_reference(src: np.ndarray, tgt: np.ndarray, k: int = 5) -> float:
    """Two-pass numpy CMD: sigmoid, per-dimension central moments, Euclidean distance per order, mean over k."""
    s = 1.0 / (1.0 + np.exp(-src))
    t = 1.0 / (1.0 + np.exp(-tgt))
    mu_s, mu_t = s.mean(axis=0), t.mean(axis=0)
    dists = [float(np.linalg.norm(mu_s - mu_t))]
    for order in range(2, k + 1):
        cm_s = ((s - mu_s) ** order).mean(axis=0)
        cm_t = ((t - mu_t) ** order).mean(axis=0)
        dists.append(float(np.linalg.norm(cm_s - cm_t)))
    return sum(dists) / k


def _cmd_proc(cols: list[str], **distance) -> DomainGapProcessor:
    """Build a cmd domain gap processor over the given columns."""
    return DomainGapProcessor(
        name="test",
        config={"columns": {"input": cols}, "distance": {"metric": "cmd", **distance}},
    )


def _cmd_selection_stats(proc: DomainGapProcessor, batches: list[dict[str, pa.Array]]) -> dict[str, pa.Array]:
    """Run batches through compute_batch_metric and reduce them as the job does."""
    outs = [proc.compute_batch_metric(batch) for batch in batches]
    merged = {key: pa.concat_arrays([out[key] for out in outs]) for key in outs[0]}
    return proc.compute(merged)


def _run_cmd(
    proc: DomainGapProcessor,
    src_batches: list[dict[str, pa.Array]],
    tgt_batches: list[dict[str, pa.Array]],
) -> float:
    """Return the cmd value between source and target batch lists."""
    delta = proc.compute_delta(_cmd_selection_stats(proc, src_batches), _cmd_selection_stats(proc, tgt_batches))
    return float(delta["cmd"].to_pylist()[0])


class TestMmdFunctions:
    """Tests for MMD (Maximum Mean Discrepancy) kernel functions."""

    def test_mmd_rbf_single_sample_src(self):
        """Verify MMD RBF returns 0 when source has single sample."""
        assert _mmd_rbf(np.array([[1.0, 2.0]]), np.array([[3.0, 4.0], [5.0, 6.0]]), 1.0) == pytest.approx(0.0)

    def test_mmd_rbf_single_sample_tgt(self):
        """Verify MMD RBF returns 0 when target has single sample."""
        assert _mmd_rbf(np.array([[1.0, 2.0], [3.0, 4.0]]), np.array([[5.0, 6.0]]), 1.0) == pytest.approx(0.0)

    def test_mmd_rbf_both_single(self):
        """Verify MMD RBF returns 0 when both source and target have single sample."""
        assert _mmd_rbf(np.array([[1.0, 2.0]]), np.array([[3.0, 4.0]]), 1.0) == pytest.approx(0.0)

    def test_mmd_poly_single_sample_src(self):
        """Verify MMD Poly returns 0 when source has single sample."""
        result = _mmd_poly(
            np.array([[1.0, 2.0]]),
            np.array([[3.0, 4.0], [5.0, 6.0]]),
            2.0,
            1.0,
            0.0,
        )
        assert result == pytest.approx(0.0)

    def test_mmd_poly_single_sample_tgt(self):
        """Verify MMD Poly returns 0 when target has single sample."""
        result = _mmd_poly(
            np.array([[1.0, 2.0], [3.0, 4.0]]),
            np.array([[5.0, 6.0]]),
            2.0,
            1.0,
            0.0,
        )
        assert result == pytest.approx(0.0)

    def test_mmd_poly_both_single(self):
        """Verify MMD Poly returns 0 when both source and target have single sample."""
        assert _mmd_poly(np.array([[1.0, 2.0]]), np.array([[3.0, 4.0]]), 2.0, 1.0, 0.0) == pytest.approx(0.0)


class TestDomainGapExtractFeatures:
    """Tests for select_features method."""

    def test_column_missing_in_batch_logs_warning(self, caplog):
        """Verify empty result and warning when input column missing from batch."""
        proc = DomainGapProcessor(
            name="test",
            config={
                "columns": {"input": ["emb"]},
                "distance": {"metric": "mmd_linear"},
            },
        )
        batch = pa.RecordBatch.from_pydict({"other_col": pa.array([1.0])})
        with caplog.at_level(logging.WARNING):
            result = proc.select_features(batch, {})
        assert result == {}


class TestFeatureWeightsMisuseWarning:
    """Tests for the feature_weights CMD-only misuse warning."""

    def test_feature_weights_with_non_cmd_metric_warns(self, caplog):
        """Verify feature_weights on a non-CMD metric logs a no-effect warning."""
        with caplog.at_level(logging.WARNING):
            DomainGapProcessor(
                name="test",
                config={
                    "columns": {"input": ["emb"]},
                    "distance": {"metric": "mmd_linear", "feature_weights": [1.0]},
                },
            )
        assert "only the 'cmd' metric uses it" in caplog.text

    def test_feature_weights_with_cmd_does_not_warn(self, caplog):
        """Verify no warning when feature_weights is used with cmd."""
        with caplog.at_level(logging.WARNING):
            DomainGapProcessor(
                name="test",
                config={
                    "columns": {"input": ["emb"]},
                    "distance": {"metric": "cmd", "feature_weights": [1.0]},
                },
            )
        assert "only the 'cmd' metric uses it" not in caplog.text

    def test_no_feature_weights_no_warning(self, caplog):
        """Verify no warning when feature_weights is unset."""
        with caplog.at_level(logging.WARNING):
            DomainGapProcessor(
                name="test",
                config={"columns": {"input": ["emb"]}, "distance": {"metric": "mmd_linear"}},
            )
        assert "only the 'cmd' metric uses it" not in caplog.text


class TestDomainGapEmbeddingContract:
    """Tests for the strict embedding input contract of compute_batch_metric."""

    def _proc(self, metric: str = "mmd_linear"):
        """Build a domain gap processor over a single 'emb' embedding column."""
        return DomainGapProcessor(
            name="test",
            config={"columns": {"input": ["emb"]}, "distance": {"metric": metric}},
        )

    def test_scalar_column_raises(self):
        """Verify a scalar numeric column fails with the guidance error."""
        proc = self._proc()
        features = {"emb": pa.array([1.0, 2.0], type=pa.float64())}
        with pytest.raises(ValueError, match=r"column 'emb' is not an embedding"):
            proc.compute_batch_metric(features)

    def test_string_column_raises(self):
        """Verify a string column fails with the guidance error naming producers."""
        proc = self._proc()
        features = {"emb": pa.array(["a", "b"])}
        with pytest.raises(ValueError, match=r"type: features_embeddings"):
            proc.compute_batch_metric(features)

    def test_variable_length_list_raises(self):
        """Verify a variable-length ListArray fails with the guidance error."""
        proc = self._proc()
        features = {"emb": pa.array([[1.0, 2.0], [3.0]])}
        with pytest.raises(ValueError, match=r"not a fixed-size list"):
            proc.compute_batch_metric(features)

    def test_fixed_size_list_of_strings_raises(self):
        """Verify a fixed-size list of strings fails (numeric elements required)."""
        proc = self._proc()
        features = {"emb": pa.array([["a", "b"], ["c", "d"]], type=pa.list_(pa.string(), 2))}
        with pytest.raises(ValueError, match=r"non-numeric elements"):
            proc.compute_batch_metric(features)

    def test_missing_column_raises(self):
        """Verify a missing column fails with the guidance error."""
        proc = self._proc()
        batch = {"other": pa.array([1.0])}
        with pytest.raises(ValueError, match=r"not present among the computed features"):
            proc.compute_batch_metric(batch)

    def test_cmd_scalar_column_raises(self):
        """Verify the CMD path enforces the same embedding contract."""
        proc = self._proc(metric="cmd")
        features = {"emb": pa.array([1.0, 2.0], type=pa.float64())}
        with pytest.raises(ValueError, match=r"column 'emb' is not an embedding"):
            proc.compute_batch_metric(features)

    def test_cmd_on_channel_less_embedding_computes(self):
        """Verify CMD runs on an embedding read from the data, with no channel metadata."""
        proc = self._proc(metric="cmd")
        features = {"emb": _fsl([[1.0] * 8, [2.0] * 8], 8)}
        result = proc.compute_batch_metric(features)

        assert result["cmd_emb_n"].to_pylist() == [2]
        for j in range(1, proc.cmd_k + 1):
            assert len(result[f"__cmd_emb_sum_{j}__"][0]) == 8

    @pytest.mark.parametrize(
        ("value_type", "values"),
        [
            (pa.float32(), [[1.0, 2.0], [3.0, 4.0]]),
            (pa.float64(), [[1.0, 2.0], [3.0, 4.0]]),
            (pa.int32(), [[1, 2], [3, 4]]),
            (pa.int64(), [[1, 2], [3, 4]]),
        ],
    )
    def test_accepts_numeric_fixed_size_lists(self, value_type, values):
        """Verify fixed-size lists of float and int types are accepted."""
        proc = self._proc()
        features = {"emb": _fsl(values, 2, value_type)}
        result = proc.compute_batch_metric(features)

        assert set(result) == {"count", "__sum__", "__sum_sq__"}
        assert result["count"].to_pylist() == [2]

    def test_wasserstein_warns_when_values_outside_range(self, caplog):
        """Verify a warning fires when most histogrammed values are out of range."""
        proc = self._proc(metric="wasserstein_1d")
        features = {"emb": _fsl([[100.0, 200.0], [300.0, 400.0]], 2)}
        with caplog.at_level(logging.WARNING):
            result = proc.compute_batch_metric(features)

        assert "fall outside the configured range" in caplog.text
        assert "__hist_counts__" in result

    def test_wasserstein_no_warning_when_values_in_range(self, caplog):
        """Verify no warning when values fit the configured range."""
        proc = self._proc(metric="wasserstein_1d")
        features = {"emb": _fsl([[0.1, -0.2], [0.3, -0.4]], 2)}
        with caplog.at_level(logging.WARNING):
            proc.compute_batch_metric(features)

        assert "fall outside the configured range" not in caplog.text

    def test_wasserstein_warns_from_one_percent_outside(self, caplog):
        """Verify the warning fires when 2 % of the values are outside the range, not only most of them."""
        proc = self._proc(metric="wasserstein_1d")
        rows = [[0.0, 0.0]] * 49 + [[10.0, 10.0]]
        with caplog.at_level(logging.WARNING):
            proc.compute_batch_metric({"emb": _fsl(rows, 2)})

        assert "2.0% of histogrammed embedding values fall outside the configured range" in caplog.text

    def test_wasserstein_clips_out_of_range_values_into_edge_bins(self):
        """Verify values outside the range count in the edge bins and the share outside is reported per side."""
        proc = self._proc(metric="wasserstein_1d")
        source = proc.compute(proc.compute_batch_metric({"emb": _fsl([[0.0, 0.0]] * 4, 2)}))
        target = proc.compute(proc.compute_batch_metric({"emb": _fsl([[0.0, 0.0]] * 3 + [[100.0, -100.0]], 2)}))

        delta = proc.compute_delta(source, target)

        # one value in four sits at the edge 3 on each dimension: W1 = 3 / 4 up to the bin centring,
        # against 0 if the value were dropped
        assert delta["wasserstein_1d"].to_pylist()[0] == pytest.approx(0.75, abs=6.0 / 32)
        assert delta["wasserstein_1d_outside_source"].to_pylist() == [0.0]
        assert delta["wasserstein_1d_outside_target"].to_pylist() == [0.25]


class TestDomainGapCmdPerDimension:
    """Tests for the per-dimension CMD computation on any embedding."""

    @staticmethod
    def _data() -> tuple[np.ndarray, np.ndarray]:
        """Return seeded source (200x6) and shifted target (150x6) matrices."""
        rng = np.random.default_rng(get_test_seed())
        src = rng.normal(0.0, 1.0, size=(200, 6))
        tgt = rng.normal(0.3, 1.4, size=(150, 6))
        return src, tgt

    def test_cmd_matches_reference_implementation(self):
        """Verify the streaming cmd equals a direct two-pass numpy reference."""
        src, tgt = self._data()
        proc = _cmd_proc(["emb"])
        value = _run_cmd(proc, [{"emb": _matrix_fsl(src)}], [{"emb": _matrix_fsl(tgt)}])

        assert value == pytest.approx(_cmd_reference(src, tgt), abs=1e-9)
        assert value > 0.0

    def test_cmd_streaming_equals_single_batch(self):
        """Verify splitting into unequal batches gives the same cmd as one batch."""
        src, tgt = self._data()
        proc = _cmd_proc(["emb"])
        single = _run_cmd(proc, [{"emb": _matrix_fsl(src)}], [{"emb": _matrix_fsl(tgt)}])
        src_batches = [{"emb": _matrix_fsl(part)} for part in np.split(src, [17, 90, 151])]
        tgt_batches = [{"emb": _matrix_fsl(part)} for part in np.split(tgt, [64, 101])]
        streamed = _run_cmd(proc, src_batches, tgt_batches)

        assert streamed == pytest.approx(single, abs=1e-12)

    def test_cmd_identical_selections_is_zero(self):
        """Verify identical source and target give cmd == 0."""
        src, _ = self._data()
        proc = _cmd_proc(["emb"])
        value = _run_cmd(proc, [{"emb": _matrix_fsl(src)}], [{"emb": _matrix_fsl(src)}])

        assert value == pytest.approx(0.0, abs=1e-12)

    def test_cmd_is_per_dimension_not_pooled(self):
        """Verify swapping dimensions is detected (pooled values identical, per-dimension not)."""
        rng = np.random.default_rng(get_test_seed())
        src = np.column_stack([rng.normal(-1.0, 0.5, 300), rng.normal(1.0, 1.5, 300)])
        tgt = src[:, ::-1].copy()
        proc = _cmd_proc(["emb"])
        value = _run_cmd(proc, [{"emb": _matrix_fsl(src)}], [{"emb": _matrix_fsl(tgt)}])

        assert value == pytest.approx(_cmd_reference(src, tgt), abs=1e-9)
        assert value > 0.1

    def test_cmd_is_blind_to_correlation(self):
        """Verify cmd ignores correlation: equal marginals score ~0 (documented limitation)."""
        rng = np.random.default_rng(get_test_seed())
        base = rng.normal(0.0, 1.0, 400)
        src = np.column_stack([base, base + rng.normal(0.0, 0.1, 400)])
        tgt = src.copy()
        tgt[:, 0] = rng.permutation(tgt[:, 0])
        proc = _cmd_proc(["emb"])
        value = _run_cmd(proc, [{"emb": _matrix_fsl(src)}], [{"emb": _matrix_fsl(tgt)}])

        assert value == pytest.approx(0.0, abs=1e-9)

    def test_cmd_ignores_channel_metadata(self):
        """Verify an emb_channels column does not change the batch sums."""
        src, _ = self._data()
        proc = _cmd_proc(["emb"])
        plain = proc.compute_batch_metric({"emb": _matrix_fsl(src)})
        with_channels = proc.compute_batch_metric(
            {"emb": _matrix_fsl(src), "emb_channels": pa.array([2] * len(src), type=pa.int64())}
        )

        assert plain.keys() == with_channels.keys()
        for key, value in plain.items():
            assert value.equals(with_channels[key]), key

    def test_cmd_multi_column_different_widths(self):
        """Verify two columns of different widths combine as a weighted average."""
        rng = np.random.default_rng(get_test_seed())
        src_a, tgt_a = rng.normal(0.0, 1.0, (120, 3)), rng.normal(0.5, 1.0, (80, 3))
        src_b, tgt_b = rng.normal(0.0, 1.0, (120, 10)), rng.normal(0.0, 2.0, (80, 10))
        proc = _cmd_proc(["emb_a", "emb_b"], feature_weights=[1.0, 3.0])
        value = _run_cmd(
            proc,
            [{"emb_a": _matrix_fsl(src_a), "emb_b": _matrix_fsl(src_b)}],
            [{"emb_a": _matrix_fsl(tgt_a), "emb_b": _matrix_fsl(tgt_b)}],
        )
        expected = (_cmd_reference(src_a, tgt_a) + 3.0 * _cmd_reference(src_b, tgt_b)) / 4.0

        assert value == pytest.approx(expected, abs=1e-9)

    def test_cmd_saturation_warning_fires_once(self, caplog):
        """Verify large-magnitude input logs one saturation warning across batches."""
        src, _ = self._data()
        proc = _cmd_proc(["emb"])
        with caplog.at_level(logging.WARNING):
            proc.compute_batch_metric({"emb": _matrix_fsl(src * 100.0)})
            proc.compute_batch_metric({"emb": _matrix_fsl(src * 100.0)})

        assert caplog.text.count("sigmoid squashes them") == 1
        assert "'emb'" in caplog.text

    def test_cmd_no_saturation_warning_in_range(self, caplog):
        """Verify unit-scale input logs no saturation warning."""
        src, _ = self._data()
        proc = _cmd_proc(["emb"])
        with caplog.at_level(logging.WARNING):
            proc.compute_batch_metric({"emb": _matrix_fsl(src)})

        assert "sigmoid squashes them" not in caplog.text

    def test_cmd_does_not_store_embeddings_by_default(self):
        """Verify cmd streams power sums only: no store_embeddings, no __emb__."""
        src, _ = self._data()
        proc = _cmd_proc(["emb"])
        result = proc.compute_batch_metric({"emb": _matrix_fsl(src)})

        assert proc.store_embeddings is False
        assert "__emb__" not in result

    def test_cmd_debug_dump_written(self, monkeypatch, tmp_path):
        """Verify DQM_ML_DEBUG writes the moment dump with length-D vectors."""
        monkeypatch.setenv("DQM_ML_DEBUG", "1")
        monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
        src, tgt = self._data()
        proc = _cmd_proc(["emb"])
        _run_cmd(proc, [{"emb": _matrix_fsl(src)}], [{"emb": _matrix_fsl(tgt)}])

        dumps = list(tmp_path.glob("debug_moments_*.npz"))
        assert len(dumps) == 1
        with np.load(dumps[0]) as data:
            assert data["emb/mean_src"].shape == (6,)
            assert int(data["emb/n_src"][0]) == 200


class TestDomainGapCompute:
    """Tests for compute method (delta aggregation)."""

    def test_empty_batch_metrics_returns_empty(self):
        """Verify empty result when batch_metrics is empty."""
        proc = DomainGapProcessor(
            name="test",
            config={
                "columns": {"input": ["emb"]},
                "distance": {"metric": "mmd_linear"},
            },
        )
        result = proc.compute(batch_metrics={})
        assert result == {}

    def test_missing_count_key_returns_empty(self):
        """Verify empty result when required count key is missing."""
        proc = DomainGapProcessor(
            name="test",
            config={
                "columns": {"input": ["emb"]},
                "distance": {"metric": "mmd_linear"},
            },
        )
        result = proc.compute(batch_metrics={"some_key": pa.array([1.0])})
        assert result == {}


class TestDomainGapResolveDevice:
    """Tests for _resolve_device method."""

    def test_auto_returns_cpu_or_cuda(self):
        """Verify auto mode returns valid device."""
        result = DomainGapProcessor._resolve_device("auto")
        assert result in ("cuda", "cpu")

    def test_explicit_device_returns_as_is(self):
        """Verify explicit device passed through unchanged."""
        assert DomainGapProcessor._resolve_device("cpu") == "cpu"
        assert DomainGapProcessor._resolve_device("cuda") == "cuda"


class TestDomainGapResolveEmbeddingPatterns:
    """Tests for _resolve_embedding_patterns method."""

    def test_wildcard_pattern_resolves(self):
        """Verify a ``cmd`` wildcard pattern resolves to every matching column, weighted 1."""
        proc = DomainGapProcessor(
            name="test",
            config={
                "columns": {"input": ["emb_*"]},
                "distance": {"metric": "cmd"},
            },
        )
        proc._resolve_embedding_patterns(["emb_a", "emb_b", "other"])
        assert proc.cmd_embedding_cols == ["emb_a", "emb_b"]
        assert proc.cmd_feature_weights == [1.0, 1.0]

    def test_no_wildcard_no_change(self):
        """Verify explicit column name passes through unchanged."""
        proc = DomainGapProcessor(
            name="test",
            config={
                "columns": {"input": ["emb"]},
                "distance": {"metric": "mmd_linear"},
            },
        )
        proc._resolve_embedding_patterns(["emb", "other"])
        assert proc.embedding_col == "emb"


def test_compute_delta_summary_empty_counts():
    """Verify _compute_delta_summary handles zero-count source/target."""
    proc = DomainGapProcessor(
        name="test",
        config={
            "columns": {"input": ["emb"]},
            "distance": {"metric": "mmd_linear"},
        },
    )
    source = {
        "count": pa.array([0], type=pa.int64()),
        "__sum__": pa.array([0.0], type=pa.float64()),
    }
    target = {
        "count": pa.array([0], type=pa.int64()),
        "__sum__": pa.array([0.0], type=pa.float64()),
    }
    result = proc._compute_delta_summary(source, target, "mmd_linear")
    assert "empty summaries" in result["note"].to_pylist()[0]


def test_compute_cmd_aggregate_missing_n_key():
    """Verify _compute_cmd_aggregate returns empty when n key missing."""
    proc = DomainGapProcessor(
        name="test",
        config={"columns": {"input": ["emb"]}, "distance": {"metric": "cmd"}},
    )
    result = proc._compute_cmd_aggregate({})
    assert result == {}


def test_compute_cmd_aggregate_zero_total_n():
    """Verify _compute_cmd_aggregate handles zero total count."""
    proc = DomainGapProcessor(
        name="test",
        config={"columns": {"input": ["emb"]}, "distance": {"metric": "cmd"}},
    )
    batch_metrics = {"cmd_emb_n": pa.array([0], type=pa.int64())}
    result = proc._compute_cmd_aggregate(batch_metrics)
    assert "cmd_emb_n" not in result


def test_compute_delta_wasserstein_missing_hist_counts():
    """Verify _compute_delta_wasserstein handles missing hist_counts."""
    proc = DomainGapProcessor(
        name="test",
        config={
            "columns": {"input": ["emb"]},
            "distance": {"metric": "mmd_linear"},
        },
    )
    result = proc._compute_delta_wasserstein({}, {})
    assert "missing hist_counts" in result["note"].to_pylist()[0]


def test_compute_delta_mmd_poly_missing_emb():
    """Verify _compute_delta_mmd_poly handles missing embedding."""
    proc = DomainGapProcessor(
        name="test",
        config={
            "columns": {"input": ["emb"]},
            "distance": {"metric": "mmd_linear"},
        },
    )
    result = proc._compute_delta_mmd_poly({}, {})
    assert "__emb__" in result["note"].to_pylist()[0]


def test_compute_delta_pad_missing_emb():
    """Verify _compute_delta_pad handles missing embedding."""
    proc = DomainGapProcessor(
        name="test",
        config={
            "columns": {"input": ["emb"]},
            "distance": {"metric": "mmd_linear"},
        },
    )
    result = proc._compute_delta_pad({}, {})
    assert "__emb__" in result["note"].to_pylist()[0]


class TestDomainGapLayerCmd:
    """Tests for _compute_layer_cmd method."""

    def test_missing_n_key_returns_none(self):
        """Verify _compute_layer_cmd returns None when n key missing."""
        proc = DomainGapProcessor(
            name="test",
            config={
                "columns": {"input": ["emb"]},
                "distance": {"metric": "mmd_linear"},
            },
        )
        assert proc._compute_layer_cmd("col", {}, {}) is None

    def test_zero_n_returns_none(self):
        """Verify _compute_layer_cmd returns None when source count is zero."""
        proc = DomainGapProcessor(
            name="test",
            config={
                "columns": {"input": ["emb"]},
                "distance": {"metric": "mmd_linear"},
            },
        )
        source = {"cmd_col_n": pa.array([0], type=pa.int64())}
        target = {"cmd_col_n": pa.array([1], type=pa.int64())}
        assert proc._compute_layer_cmd("col", source, target) is None

    def test_missing_power_sum_returns_none(self):
        """Verify _compute_layer_cmd returns None when power sum keys missing."""
        proc = DomainGapProcessor(
            name="test",
            config={
                "columns": {"input": ["emb"]},
                "distance": {"metric": "cmd", "k": 5},
            },
        )
        source = {"cmd_col_n": pa.array([5], type=pa.int64())}
        target = {"cmd_col_n": pa.array([5], type=pa.int64())}
        assert proc._compute_layer_cmd("col", source, target) is None


class TestDomainGapExtremeValues:
    """Tests for extreme numerical values in kernel/summary parameters."""

    @pytest.mark.parametrize("gamma", [0.0, 1e-10, 1e10])
    def test_mmd_rbf_extreme_gamma(self, gamma: float) -> None:
        """Verify MMD RBF handles extreme gamma values without overflow."""
        src = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
        tgt = np.array([[5.0, 6.0], [7.0, 8.0]], dtype=np.float64)
        result = _mmd_rbf(src, tgt, gamma)
        assert np.isfinite(result)
        assert result >= 0.0

    def test_mmd_rbf_gamma_zero_identical(self) -> None:
        """Verify MMD RBF returns 0 for identical embeddings with gamma=0."""
        src = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
        result = _mmd_rbf(src, src, 0.0)
        assert result == pytest.approx(0.0)

    @pytest.mark.parametrize("gamma", [0.0, 1e10])
    def test_mmd_poly_extreme_gamma(self, gamma: float) -> None:
        """Verify MMD Poly handles extreme gamma values."""
        src = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
        tgt = np.array([[5.0, 6.0], [7.0, 8.0]], dtype=np.float64)
        result = _mmd_poly(src, tgt, 3.0, gamma, 1.0)
        assert np.isfinite(result)
        assert result >= 0.0

    @pytest.mark.parametrize("degree", [0.0, 1.0, 100.0])
    def test_mmd_poly_extreme_degree(self, degree: float) -> None:
        """Verify MMD Poly handles extreme polynomial degree."""
        src = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
        tgt = np.array([[5.0, 6.0], [7.0, 8.0]], dtype=np.float64)
        result = _mmd_poly(src, tgt, degree, 1.0, 1.0)
        assert np.isfinite(result)
        assert result >= 0.0

    @pytest.mark.parametrize("coefficient0", [0.0, -1.0, 1e10])
    def test_mmd_poly_extreme_coefficient0(self, coefficient0: float) -> None:
        """Verify MMD Poly handles extreme coefficient0 values."""
        src = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
        tgt = np.array([[5.0, 6.0], [7.0, 8.0]], dtype=np.float64)
        result = _mmd_poly(src, tgt, 3.0, 1.0, coefficient0)
        assert np.isfinite(result)
        assert result >= 0.0

    def test_fid_epsilon_zero(self) -> None:
        """Verify FID computation works with epsilon=0."""
        proc = DomainGapProcessor(
            name="test",
            config={
                "columns": {"input": ["emb"]},
                "distance": {"metric": "fid", "epsilon": 0.0},
            },
        )
        embed_dim = 3
        n_src = 5
        n_tgt = 5
        src_emb = np.random.default_rng(get_test_seed()).normal(size=(n_src, embed_dim))
        tgt_emb = np.random.default_rng(99).normal(size=(n_tgt, embed_dim))
        src = {
            "count": pa.array([n_src], type=pa.int64()),
            "__sum__": pa.FixedSizeListArray.from_arrays(pa.array(src_emb.sum(axis=0)), embed_dim),
            "__sum_sq__": pa.FixedSizeListArray.from_arrays(pa.array((src_emb * src_emb).sum(axis=0)), embed_dim),
            "__sum_outer__": pa.FixedSizeListArray.from_arrays(
                pa.array((src_emb.T @ src_emb).reshape(-1)),
                embed_dim * embed_dim,
            ),
        }
        tgt = {
            "count": pa.array([n_tgt], type=pa.int64()),
            "__sum__": pa.FixedSizeListArray.from_arrays(pa.array(tgt_emb.sum(axis=0)), embed_dim),
            "__sum_sq__": pa.FixedSizeListArray.from_arrays(pa.array((tgt_emb * tgt_emb).sum(axis=0)), embed_dim),
            "__sum_outer__": pa.FixedSizeListArray.from_arrays(
                pa.array((tgt_emb.T @ tgt_emb).reshape(-1)),
                embed_dim * embed_dim,
            ),
        }
        result = proc._compute_delta_summary(src, tgt, "fid")
        assert "fid" in result
        val = result["fid"].to_pylist()[0]
        assert np.isfinite(val)
        assert val >= 0.0

    def test_fid_epsilon_tiny_singular_cov(self) -> None:
        """Verify FID handles tiny epsilon with singular covariance."""
        proc = DomainGapProcessor(
            name="test",
            config={
                "columns": {"input": ["emb"]},
                "distance": {"metric": "fid", "epsilon": 1e-12},
            },
        )
        embed_dim = 3
        n = 5
        src_emb = np.ones((n, embed_dim)) * 5.0
        tgt_emb = np.ones((n, embed_dim))
        src = {
            "count": pa.array([n], type=pa.int64()),
            "__sum__": pa.FixedSizeListArray.from_arrays(pa.array(src_emb.sum(axis=0)), embed_dim),
            "__sum_sq__": pa.FixedSizeListArray.from_arrays(pa.array((src_emb * src_emb).sum(axis=0)), embed_dim),
            "__sum_outer__": pa.FixedSizeListArray.from_arrays(
                pa.array((src_emb.T @ src_emb).reshape(-1)),
                embed_dim * embed_dim,
            ),
        }
        tgt = {
            "count": pa.array([n], type=pa.int64()),
            "__sum__": pa.FixedSizeListArray.from_arrays(pa.array(tgt_emb.sum(axis=0)), embed_dim),
            "__sum_sq__": pa.FixedSizeListArray.from_arrays(pa.array((tgt_emb * tgt_emb).sum(axis=0)), embed_dim),
            "__sum_outer__": pa.FixedSizeListArray.from_arrays(
                pa.array((tgt_emb.T @ tgt_emb).reshape(-1)),
                embed_dim * embed_dim,
            ),
        }
        result = proc._compute_delta_summary(src, tgt, "fid")
        assert "fid" in result
        val = result["fid"].to_pylist()[0]
        assert np.isfinite(val)
        assert val >= 0.0

    def test_cmd_feature_weights_all_zero(self) -> None:
        """Verify CMD handles all-zero feature weights."""
        proc = DomainGapProcessor(
            name="test",
            config={
                "columns": {"input": ["emb_a", "emb_b"]},
                "distance": {"metric": "cmd", "feature_weights": [0.0, 0.0]},
            },
        )
        source = {"cmd_emb_a_n": pa.array([5], type=pa.int64())}
        target = {"cmd_emb_a_n": pa.array([5], type=pa.int64())}
        result = proc._compute_delta_cmd(source, target)
        assert "no valid layers" in result["note"].to_pylist()[0]

    def test_delta_mmd_rbf_identical_embeddings(self) -> None:
        """Verify MMD RBF returns 0 for identical source/target embeddings."""
        proc = DomainGapProcessor(
            name="test",
            config={
                "columns": {"input": ["emb"]},
                "distance": {"metric": "mmd_rbf"},
            },
        )
        dim = 2
        emb = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float64)
        vals = emb.reshape(-1)
        src = {"__emb__": pa.FixedSizeListArray.from_arrays(pa.array(vals), dim)}
        tgt = {"__emb__": pa.FixedSizeListArray.from_arrays(pa.array(vals), dim)}
        result = proc._compute_delta_mmd_rbf(src, tgt)
        val = result["mmd_rbf"].to_pylist()[0]
        assert val == pytest.approx(0.0)

    def test_delta_mmd_poly_identical_embeddings(self) -> None:
        """Verify MMD Poly returns 0 for identical source/target embeddings."""
        proc = DomainGapProcessor(
            name="test",
            config={
                "columns": {"input": ["emb"]},
                "distance": {
                    "metric": "mmd_poly",
                    "kernel_params": {"degree": 2.0, "coefficient0": 0.0},
                },
            },
        )
        dim = 2
        emb = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float64)
        vals = emb.reshape(-1)
        src = {"__emb__": pa.FixedSizeListArray.from_arrays(pa.array(vals), dim)}
        tgt = {"__emb__": pa.FixedSizeListArray.from_arrays(pa.array(vals), dim)}
        result = proc._compute_delta_mmd_poly(src, tgt)
        val = result["mmd_poly"].to_pylist()[0]
        assert val == pytest.approx(0.0)

    def test_mmd_poly_negative_gamma(self) -> None:
        """Verify MMD Poly handles negative gamma."""
        src = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
        tgt = np.array([[5.0, 6.0], [7.0, 8.0]], dtype=np.float64)
        result = _mmd_poly(src, tgt, 3.0, -1.0, 1.0)
        assert np.isfinite(result)
        assert result >= 0.0

    def test_mmd_poly_fractional_degree(self) -> None:
        """Verify MMD Poly handles fractional polynomial degree."""
        src = np.array([[1.0, 2.0]], dtype=np.float64)
        tgt = np.array([[3.0, 4.0]], dtype=np.float64)
        result = _mmd_poly(src, tgt, 1.5, 1.0, 1.0)
        assert np.isfinite(result)

    def test_mmd_rbf_gamma_extreme_small(self) -> None:
        """Verify MMD RBF handles extremely small gamma."""
        src = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
        tgt = np.array([[5.0, 6.0], [7.0, 8.0]], dtype=np.float64)
        result = _mmd_rbf(src, tgt, 1e-10)
        assert np.isfinite(result)

    def test_mmd_rbf_gamma_extreme_large(self) -> None:
        """Verify MMD RBF handles extremely large gamma."""
        src = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
        tgt = np.array([[5.0, 6.0], [7.0, 8.0]], dtype=np.float64)
        result = _mmd_rbf(src, tgt, 1e10)
        assert np.isfinite(result)

    def test_mmd_poly_degree_zero(self) -> None:
        """Verify MMD Poly handles zero degree."""
        src = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
        tgt = np.array([[5.0, 6.0], [7.0, 8.0]], dtype=np.float64)
        result = _mmd_poly(src, tgt, 0.0, 1.0, 1.0)
        assert np.isfinite(result)

    def test_mmd_poly_extreme_coefficient0_negative(self) -> None:
        """Verify MMD Poly handles extreme negative coefficient0."""
        src = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
        tgt = np.array([[5.0, 6.0], [7.0, 8.0]], dtype=np.float64)
        result = _mmd_poly(src, tgt, 3.0, 1.0, -1000.0)
        assert np.isfinite(result)

    def test_mmd_poly_extreme_gamma_negative_large(self) -> None:
        """Verify MMD Poly handles extreme negative gamma."""
        src = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
        tgt = np.array([[5.0, 6.0], [7.0, 8.0]], dtype=np.float64)
        result = _mmd_poly(src, tgt, 3.0, -1e6, 1.0)
        assert np.isfinite(result)

    def test_batch_metric_cmd_k_zero(self) -> None:
        """Verify compute_batch_metric works with CMD k=0."""
        proc = DomainGapProcessor(
            name="test",
            config={
                "columns": {"input": ["emb"]},
                "distance": {"metric": "cmd", "k": 0},
            },
        )
        dim = 2
        vals = pa.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], type=pa.float64())
        features = {"emb": pa.FixedSizeListArray.from_arrays(vals, dim)}
        result = proc.compute_batch_metric(features)
        assert result != {}

    def test_batch_metric_cmd_k_large(self) -> None:
        """Verify compute_batch_metric works with large CMD k."""
        proc = DomainGapProcessor(
            name="test",
            config={
                "columns": {"input": ["emb"]},
                "distance": {"metric": "cmd", "k": 50},
            },
        )
        dim = 2
        vals = pa.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], type=pa.float64())
        features = {"emb": pa.FixedSizeListArray.from_arrays(vals, dim)}
        result = proc.compute_batch_metric(features)
        assert "cmd_emb_n" in result
        assert f"__cmd_emb_sum_{proc.cmd_k}__" in result

    def test_delta_cmd_k_zero(self) -> None:
        """Verify _compute_delta_cmd handles k=0."""
        proc = DomainGapProcessor(
            name="test",
            config={
                "columns": {"input": ["emb"]},
                "distance": {"metric": "cmd", "k": 0},
            },
        )
        source = {"cmd_emb_n": pa.array([3], type=pa.int64())}
        target = {"cmd_emb_n": pa.array([3], type=pa.int64())}
        result = proc._compute_delta_cmd(source, target)
        assert "no valid layers" in result["note"].to_pylist()[0]

    def test_batch_metric_wasserstein_bins_one(self) -> None:
        """Verify compute_batch_metric works with Wasserstein bins=1."""
        proc = DomainGapProcessor(
            name="test",
            config={
                "columns": {"input": ["emb"]},
                "distance": {"metric": "wasserstein_1d"},
                "summary": {"histogram": {"dims": 2, "bins": 1, "range": [-3.0, 3.0]}},
            },
        )
        dim = 2
        vals = pa.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], type=pa.float64())
        features = {"emb": pa.FixedSizeListArray.from_arrays(vals, dim)}
        result = proc.compute_batch_metric(features)
        assert result != {}

    def test_batch_metric_wasserstein_bins_large(self) -> None:
        """Verify compute_batch_metric works with large Wasserstein bins."""
        proc = DomainGapProcessor(
            name="test",
            config={
                "columns": {"input": ["emb"]},
                "distance": {"metric": "wasserstein_1d"},
                "summary": {
                    "histogram": {
                        "dims": 2,
                        "bins": 100000,
                        "range": [-3.0, 3.0],
                    }
                },
            },
        )
        dim = 2
        vals = pa.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], type=pa.float64())
        features = {"emb": pa.FixedSizeListArray.from_arrays(vals, dim)}
        result = proc.compute_batch_metric(features)
        assert result != {}

    def test_delta_wasserstein_range_zero_width(self) -> None:
        """Verify _compute_delta_wasserstein handles zero-width range."""
        proc = DomainGapProcessor(
            name="test",
            config={
                "columns": {"input": ["emb"]},
                "distance": {"metric": "wasserstein_1d"},
                "summary": {"histogram": {"dims": 2, "bins": 10, "range": [0.0, 0.0]}},
            },
        )
        source = {
            "hist_dims": pa.array([2], type=pa.int64()),
            "__hist_counts__": pa.array(
                [
                    pa.array([1] * 10, type=pa.int64()),
                    pa.array([1] * 10, type=pa.int64()),
                ],
                type=pa.list_(pa.int64()),
            ),
        }
        target = {
            "hist_dims": pa.array([2], type=pa.int64()),
            "__hist_counts__": pa.array(
                [
                    pa.array([1] * 10, type=pa.int64()),
                    pa.array([1] * 10, type=pa.int64()),
                ],
                type=pa.list_(pa.int64()),
            ),
        }
        result = proc._compute_delta_wasserstein(source, target)
        assert "wasserstein_1d" in result

    def test_delta_wasserstein_range_reversed(self) -> None:
        """Verify _compute_delta_wasserstein handles reversed range."""
        proc = DomainGapProcessor(
            name="test",
            config={
                "columns": {"input": ["emb"]},
                "distance": {"metric": "wasserstein_1d"},
                "summary": {"histogram": {"dims": 2, "bins": 10, "range": [5.0, -5.0]}},
            },
        )
        source = {
            "hist_dims": pa.array([2], type=pa.int64()),
            "__hist_counts__": pa.array(
                [
                    pa.array([1] * 10, type=pa.int64()),
                    pa.array([1] * 10, type=pa.int64()),
                ],
                type=pa.list_(pa.int64()),
            ),
        }
        target = {
            "hist_dims": pa.array([2], type=pa.int64()),
            "__hist_counts__": pa.array(
                [
                    pa.array([1] * 10, type=pa.int64()),
                    pa.array([1] * 10, type=pa.int64()),
                ],
                type=pa.list_(pa.int64()),
            ),
        }
        result = proc._compute_delta_wasserstein(source, target)
        assert "wasserstein_1d" in result


class TestDomainGapFloat64Accumulation:
    """Float32 embeddings are converted to float64 before any sum."""

    @staticmethod
    def _proc(metric: str, **summary) -> DomainGapProcessor:
        """Build a domain gap processor over 'emb' with optional summary settings."""
        config: dict = {"columns": {"input": ["emb"]}, "distance": {"metric": metric}}
        if summary:
            config["summary"] = summary
        return DomainGapProcessor(name="test", config=config)

    @staticmethod
    def _typed_fsl(mat: np.ndarray, value_type: pa.DataType) -> pa.FixedSizeListArray:
        """Build a FixedSizeListArray of the given value type from an (N, D) matrix."""
        return pa.FixedSizeListArray.from_arrays(pa.array(mat.reshape(-1), type=value_type), mat.shape[1])

    def _stats(self, proc: DomainGapProcessor, mat: np.ndarray, value_type: pa.DataType, sizes: list[int]):
        """Run ``mat`` through the processor in batches of the given sizes, then aggregate."""
        outs, start = [], 0
        for size in sizes:
            outs.append(proc.compute_batch_metric({"emb": self._typed_fsl(mat[start : start + size], value_type)}))
            start += size
        merged = {key: pa.concat_arrays([out[key] for out in outs]) for key in outs[0]}
        return proc.compute(merged)

    def test_offset_float32_variance_matches_float64(self):
        """Float32 data with mean 1000, std 1 keeps its variance (it came out negative before)."""
        rng = np.random.default_rng(get_test_seed())
        mat = rng.normal(1000.0, 1.0, size=(100_000, 8)).astype(np.float32)
        ref = mat.astype(np.float64)
        stats = self._stats(self._proc("klmvn_diag"), mat, pa.float32(), [len(mat)])

        n = stats["count"].to_pylist()[0]
        sum_vec = np.array(stats["__sum__"][0].as_py())
        sum_sq = np.array(stats["__sum_sq__"][0].as_py())
        np.testing.assert_allclose(sum_sq, (ref * ref).sum(axis=0), rtol=1e-9)
        variance = sum_sq / n - (sum_vec / n) ** 2
        # Same one-pass formula on the float64 reference: accumulation only.
        np.testing.assert_allclose(variance, (ref * ref).sum(axis=0) / n - ref.mean(axis=0) ** 2, rtol=1e-9)
        # Against the two-pass variance, the one-pass formula itself cancels ~1e-8.
        np.testing.assert_allclose(variance, ref.var(axis=0), rtol=1e-6)

    @pytest.mark.parametrize("metric", ["mmd_linear", "klmvn_diag", "fid", "wasserstein_1d", "cmd", "mmd_rbf"])
    def test_float32_and_float64_inputs_agree(self, metric):
        """The same values stored as float32 or float64 give the same result.

        The data is rounded to float32 first, so both inputs hold identical
        values; only the storage type differs. Results agree to float64
        rounding (rtol 1e-12), since both paths compute in float64.
        """
        rng = np.random.default_rng(get_test_seed())
        src = rng.normal(size=(200, 4)).astype(np.float32)
        tgt = (rng.normal(size=(150, 4)) + 0.3).astype(np.float32)
        results = []
        for value_type in (pa.float32(), pa.float64()):
            proc = self._proc(metric, **({"histogram": {"dims": 4}} if metric == "wasserstein_1d" else {}))
            delta = proc.compute_delta(
                self._stats(proc, src, value_type, [64, 64, 72]),
                self._stats(proc, tgt, value_type, [100, 50]),
            )
            assert metric in delta, delta
            results.append(float(delta[metric].to_pylist()[0]))
        assert results[0] == pytest.approx(results[1], rel=1e-12)

    def test_int8_input_does_not_overflow(self):
        """Int8 values up to 127 give an exact sum_sq (no overflow in the input type)."""
        mat = np.full((1000, 3), 127, dtype=np.int8)
        stats = self._stats(self._proc("klmvn_diag"), mat, pa.int8(), [1000])
        assert stats["__sum_sq__"][0].as_py() == [1000 * 127 * 127] * 3

    def test_stored_embeddings_keep_input_type(self):
        """__emb__ after compute stays float32 (no float64 copy)."""
        rng = np.random.default_rng(get_test_seed())
        mat = rng.normal(size=(30, 4)).astype(np.float32)
        stats = self._stats(self._proc("mmd_rbf"), mat, pa.float32(), [10, 20])
        assert stats["__emb__"].type == pa.list_(pa.float32(), 4)
        np.testing.assert_array_equal(stats["__emb__"].flatten().to_numpy().reshape(30, 4), mat)

    def test_batch_invariance_float32(self):
        """One batch and uneven batches give the same statistics (float32 input)."""
        rng = np.random.default_rng(get_test_seed())
        mat = rng.normal(5.0, 2.0, size=(500, 6)).astype(np.float32)
        one = self._stats(self._proc("fid"), mat, pa.float32(), [500])
        many = self._stats(self._proc("fid"), mat, pa.float32(), [7, 193, 1, 299])
        assert one["count"].to_pylist() == many["count"].to_pylist()
        for key in ("__sum__", "__sum_sq__", "__sum_outer__"):
            np.testing.assert_allclose(one[key][0].as_py(), many[key][0].as_py(), rtol=1e-12)


class TestDomainGapWorkingTotalsAreInternal:
    """The gap's working totals never reach the metrics output."""

    @pytest.mark.parametrize(
        "metric", ["mmd_linear", "klmvn_diag", "fid", "wasserstein_1d", "cmd", "mmd_rbf", "mmd_poly", "pad"]
    )
    def test_compute_returns_no_visible_list(self, metric):
        """Every list-valued key of compute() uses an internal ``__x__`` name; ``count`` stays visible."""
        rng = np.random.default_rng(get_test_seed())
        mat = rng.normal(size=(40, 4)).astype(np.float32)
        proc = DomainGapProcessor(
            name="test",
            config={
                "columns": {"input": ["emb"]},
                "distance": {"metric": metric},
                **({"summary": {"histogram": {"dims": 4}}} if metric == "wasserstein_1d" else {}),
            },
        )
        emb = pa.FixedSizeListArray.from_arrays(pa.array(mat.reshape(-1)), 4)
        stats = proc.compute(proc.compute_batch_metric({"emb": emb}))

        visible = {k: v for k, v in stats.items() if not (k.startswith("__") and k.endswith("__"))}
        lists = [k for k, v in visible.items() if pa.types.is_list(v.type) or pa.types.is_fixed_size_list(v.type)]
        assert lists == []
        if metric != "cmd":
            assert visible["count"].to_pylist() == [40]
