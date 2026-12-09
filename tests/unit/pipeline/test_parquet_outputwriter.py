"""Unit tests for the Parquet output writer.

This module contains unit tests that verify the ParquetOutputWriter
class correctly writes metrics and features to Parquet files.
"""

import logging

from dqm_ml_job.outputwriter.metric_columns import build_metric_column
from dqm_ml_job.outputwriter.parquet import ParquetOutputWriter
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest


def test_parquet_output_writer_creates_directory(temp_output_path):
    """Test that ParquetOutputWriter creates the output directory if it doesn't exist."""
    output_path_pattern = str(temp_output_path / "metrics.parquet")

    config = {"path_pattern": output_path_pattern, "columns": ["metric_name", "value"]}
    writer = ParquetOutputWriter(name="test_writer", config=config)

    metrics_data = {
        "selection_1": {"completeness": {"metric_name": "completeness", "value": 0.9}},
        "selection_2": {"completeness": {"metric_name": "completeness", "value": 0.85}},
    }

    # Ensure the directory does not exist initially
    assert not temp_output_path.exists()

    writer.write_metrics_dict(metrics_data)
    writer.flush()

    # Assert that the directory was created and the file exists
    assert temp_output_path.exists()
    assert (temp_output_path / "metrics.parquet").is_file()

    # Verify content (optional, but good practice)
    table = pq.read_table(output_path_pattern)
    assert table.num_rows == 2
    assert table.column_names == ["selection", "metric_name", "value"]
    assert table.column("selection").to_pylist() == ["selection_1", "selection_2"]
    assert table.column("value").to_pylist() == [0.9, 0.85]


def test_write_table_missing_column_logs(caplog, tmp_path):
    """Logs an error when a required column is missing from the written table."""
    writer = ParquetOutputWriter(
        name="test",
        config={"path_pattern": str(tmp_path / "test.parquet"), "columns": ["required_col"]},
    )
    with caplog.at_level(logging.ERROR):
        writer.write_table("sel1", {"wrong_col": pa.array([1.0])}, 0)
    assert "Missing" in caplog.text


def test_write_metrics_dict_with_pa_array_value(temp_output_path):
    """Writes metrics whose values are PyArrow arrays correctly."""
    output_path_pattern = str(temp_output_path / "metrics_arr.parquet")
    writer = ParquetOutputWriter(
        name="test",
        config={"path_pattern": output_path_pattern, "columns": ["vals"]},
    )
    metrics = {"sel1": {"some_proc": {"vals": pa.array([1.0])}}}
    writer.write_metrics_dict(metrics)
    writer.flush()
    table = pq.read_table(output_path_pattern)
    assert table.num_rows == 1


def test_write_metrics_dict_disambiguates_colliding_names(temp_output_path):
    """Two processors emitting the same metric name each keep their own value.

    ``_metadata`` is emitted by both Completeness and Representativeness;
    the flattened output carries ``{processor}_metadata`` for each
    instead of silently keeping only the last writer's value.
    """
    output_path_pattern = str(temp_output_path / "metrics_dup.parquet")
    writer = ParquetOutputWriter(
        name="test",
        config={"path_pattern": output_path_pattern, "columns": ["_metadata"]},
    )
    metrics = {
        "sel1": {
            "completeness": {"_metadata": {"a": 1}, "comp_score": 0.9},
            "representativeness": {"_metadata": {"b": 2}, "repr_score": 0.8},
        },
        "sel2": {
            "completeness": {"_metadata": {"a": 3}, "comp_score": 0.7},
            "representativeness": {"_metadata": {"b": 4}, "repr_score": 0.6},
        },
    }

    writer.write_metrics_dict(metrics)
    writer.flush()

    table = pq.read_table(output_path_pattern)
    assert table.column_names == [
        "selection",
        "completeness_metadata",
        "comp_score",
        "representativeness_metadata",
        "repr_score",
    ]
    assert table.column("completeness_metadata").to_pylist() == [{"a": 1}, {"a": 3}]
    assert table.column("representativeness_metadata").to_pylist() == [{"b": 2}, {"b": 4}]


def test_write_metrics_dict_drops_dunder_channels(temp_output_path):
    """Internal ``__name__`` channels are not written to the output."""
    output_path_pattern = str(temp_output_path / "metrics_dunder.parquet")
    writer = ParquetOutputWriter(
        name="test",
        config={"path_pattern": output_path_pattern, "columns": ["mmd"]},
    )
    metrics = {
        "sel1": {"gap": {"__emb__": pa.array([1.0, 2.0]), "mmd": 0.5}},
        "sel2": {"gap": {"__emb__": pa.array([3.0, 4.0]), "mmd": 0.6}},
    }

    writer.write_metrics_dict(metrics)
    writer.flush()

    table = pq.read_table(output_path_pattern)
    assert table.column_names == ["selection", "mmd"]
    assert table.column("mmd").to_pylist() == [0.5, 0.6]


def test_write_table_creates_directory(temp_output_path):
    """Creates nested output directory when it does not exist."""
    output_path_pattern = str(temp_output_path / "sub" / "features.parquet")
    writer = ParquetOutputWriter(
        name="test",
        config={"path_pattern": output_path_pattern, "columns": ["feat"]},
    )
    assert not temp_output_path.exists()
    writer.write_table("sel1", {"feat": pa.array([1.0])}, 0)
    writer.flush()
    assert temp_output_path.exists()


def _write_metrics(path, metrics):
    """Write ``metrics`` through the writer and read the table back."""
    writer = ParquetOutputWriter(name="test", config={"path_pattern": str(path)})
    writer.write_metrics_dict(metrics)
    writer.flush()
    return pq.read_table(str(path))


def test_write_metrics_dict_list_values_become_list_columns(temp_output_path):
    """Python lists, numpy arrays and Arrow list arrays are written as list cells."""
    fixed = pa.FixedSizeListArray.from_arrays(pa.array([1.0, 2.0]), 2)
    metrics = {
        "s1": {"hist": {"edges": [0.0, 1.0, 2.0], "counts": np.array([3, 4]), "fit": fixed, "n": 7}},
        "s2": {"hist": {"edges": [0.0, 2.0, 4.0], "counts": np.array([5, 6]), "fit": fixed, "n": 11}},
    }
    table = _write_metrics(temp_output_path / "m.parquet", metrics)
    assert table.column("edges").to_pylist() == [[0.0, 1.0, 2.0], [0.0, 2.0, 4.0]]
    assert table.column("counts").to_pylist() == [[3, 4], [5, 6]]
    assert table.column("fit").to_pylist() == [[1.0, 2.0], [1.0, 2.0]]
    assert table.column("n").to_pylist() == [7, 11]
    assert table.schema.field("counts").type == pa.list_(pa.int64())


def test_write_metrics_dict_matrix_round_trip(temp_output_path):
    """A 2-D float64 array is written as ``list<list<double>>`` and read back as the same matrix."""
    matrix = np.random.default_rng(0).normal(size=(3, 4))
    metrics = {
        "train": {"fit": {"emb_pca_components": matrix, "emb_pca_count": 9}},
        "test": {"comp": {"completeness": 1.0}},
    }
    path = temp_output_path / "m.parquet"
    table = _write_metrics(path, metrics)
    assert table.schema.field("emb_pca_components").type == pa.list_(pa.list_(pa.float64()))
    rows = table.column("emb_pca_components").to_pylist()
    assert np.array_equal(np.asarray(rows[0]), matrix)
    assert rows[1] is None


def test_write_metrics_dict_dunder_lists_never_written(temp_output_path):
    """Internal ``__name__`` keys holding lists or arrays stay out of the file."""
    metrics = {"s1": {"gap": {"__sum__": np.ones(4), "__hist_counts__": [1, 2], "count": pa.array([40])}}}
    table = _write_metrics(temp_output_path / "m.parquet", metrics)
    assert table.column_names == ["selection", "count"]
    assert table.column("count").to_pylist() == [40]


def test_write_metrics_dict_union_of_keys(temp_output_path):
    """A metric in some selections only → null in the others; columns in first-seen order."""
    metrics = {
        "s1": {"p": {"a": 1.0, "hist": [1, 2]}},
        "s2": {"p": {"b": 2.0}},
        "s3": {"p": {"a": 3.0, "c": "x"}},
    }
    table = _write_metrics(temp_output_path / "m.parquet", metrics)
    assert table.column_names == ["selection", "a", "hist", "b", "c"]
    assert table.column("a").to_pylist() == [1.0, None, 3.0]
    assert table.column("hist").to_pylist() == [[1, 2], None, None]
    assert table.column("c").to_pylist() == [None, None, "x"]


def test_write_metrics_dict_prefixes_colliding_histogram_keys(temp_output_path):
    """Two producers of ``age_hist_edges`` → ``{processor}_age_hist_edges`` columns."""
    metrics = {"s1": {"fine": {"age_hist_edges": [0.0, 0.5, 1.0]}, "coarse": {"age_hist_edges": [0.0, 1.0]}}}
    table = _write_metrics(temp_output_path / "m.parquet", metrics)
    assert table.column_names == ["selection", "fine_age_hist_edges", "coarse_age_hist_edges"]


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([np.zeros(3, np.float32), np.ones(2, np.float32)], pa.list_(pa.float32())),
        ([np.zeros((2, 3), np.float32), np.ones((1, 3), np.float32)], pa.list_(pa.list_(pa.float32()))),
        ([np.zeros(3), np.ones(2)], pa.list_(pa.float64())),
        ([np.arange(3), np.arange(2)], pa.list_(pa.int64())),
        ([np.zeros(3, np.float32), None], pa.list_(pa.float32())),
        ([np.array(["the", "of"]), np.array(["a", "longer"])], pa.list_(pa.string())),
        (
            [pa.array([[1.0, 2.0]], pa.list_(pa.float32())), pa.array([[3.0]], pa.list_(pa.float32()))],
            pa.list_(pa.float32()),
        ),
        (
            [pa.array([[1.0]], pa.list_(pa.float32())), pa.array([[1.0]], pa.list_(pa.float64()))],
            pa.list_(pa.float64()),
        ),
    ],
    ids=["f32-1d", "f32-2d", "f64", "int64", "with-null", "str", "arrow-same-type", "arrow-mixed-types"],
)
def test_build_metric_column_types(values, expected):
    """Numpy arrays keep dtype and rank; one Arrow list type is kept; mixed types go through Python."""
    column = build_metric_column(values)
    assert column.type == expected
    assert len(column) == len(values)
    assert column.to_pylist()[0] == (
        values[0].to_pylist()[0] if isinstance(values[0], pa.Array) else values[0].tolist()
    )


def test_build_metric_column_scalar_arrow_array_is_a_scalar():
    """A 1-element non-list Arrow array is one scalar cell (a processor's 1-element result)."""
    assert build_metric_column([pa.array([40]), pa.array([12])]).to_pylist() == [40, 12]


def test_write_metrics_dict_scalars_unchanged(temp_output_path):
    """Scalar-only metrics give the same table as before list support."""
    metrics = {"s1": {"p": {"x": 0.5, "label": "ok"}}, "s2": {"p": {"x": 0.25, "label": "bad"}}}
    table = _write_metrics(temp_output_path / "m.parquet", metrics)
    expected = pa.table({"selection": ["s1", "s2"], "x": [0.5, 0.25], "label": ["ok", "bad"]})
    assert table.equals(expected)


def test_write_metrics_dict_placeholder_path_one_file(temp_output_path):
    """A ``{}`` placeholder in the metrics path still gives one file holding every selection."""
    writer = ParquetOutputWriter(name="test", config={"path_pattern": str(temp_output_path / "metrics{}.parquet")})
    writer.write_metrics_dict({"s1": {"p": {"edges": [0.0, 1.0]}}, "s2": {"p": {"edges": [0.0, 2.0]}}})
    writer.flush()
    files = sorted(p.name for p in temp_output_path.iterdir())
    assert files == ["metrics.parquet"]
    table = pq.read_table(str(temp_output_path / "metrics.parquet"))
    assert table.column("selection").to_pylist() == ["s1", "s2"]
