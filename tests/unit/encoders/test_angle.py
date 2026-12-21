"""Unit tests for the ``angle`` transform (features).

The sine and the cosine of known angles in degrees and radians; 359° and 1°
give close values; nulls stay null; output names follow the input columns.
"""

import math

from dqm_ml_encoders import AngleProcessor
from dqm_ml_encoders.features.angle import sin_cos
import numpy as np
import pyarrow as pa
import pytest


def _compute(values: list[float | None], unit: str) -> dict[str, list]:
    processor = AngleProcessor("angle", {"columns": {"input": ["heading"]}, "unit": unit})
    batch = pa.RecordBatch.from_arrays([pa.array(values, type=pa.float64())], names=["heading"])
    return {name: array.to_pylist() for name, array in processor.compute_features(batch, {}).items()}


def test_known_degrees() -> None:
    """0° is (0, 1), 90° is (1, 0), 180° is (0, -1)."""
    sin, cos = sin_cos(np.array([0.0, 90.0, 180.0]), "degrees")
    np.testing.assert_allclose(sin, [0.0, 1.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(cos, [1.0, 0.0, -1.0], atol=1e-12)


def test_radians() -> None:
    """In radians, pi / 2 is (1, 0) and pi is (0, -1)."""
    sin, cos = sin_cos(np.array([math.pi / 2, math.pi]), "radians")
    np.testing.assert_allclose(sin, [1.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(cos, [0.0, -1.0], atol=1e-12)


def test_359_and_1_degrees_are_close() -> None:
    """359° and 1° are 2° apart on the circle, while their raw values are 358 apart."""
    sin, cos = sin_cos(np.array([359.0, 1.0]), "degrees")
    distance = math.hypot(sin[0] - sin[1], cos[0] - cos[1])
    assert distance == pytest.approx(2 * math.sin(math.radians(1.0)))
    # Their mean on the circle points at 0°, not at 180°.
    assert math.degrees(math.atan2(sin.mean(), cos.mean())) == pytest.approx(0.0, abs=1e-9)


def test_output_columns_and_type() -> None:
    """Two float64 columns ``<column>_sin`` and ``<column>_cos``; an integer input works."""
    processor = AngleProcessor("angle", {"columns": {"input": ["heading"]}, "unit": "degrees"})
    batch = pa.RecordBatch.from_arrays([pa.array([0, 90], type=pa.int32())], names=["heading"])
    out = processor.compute_features(batch, {})
    assert list(out) == ["heading_sin", "heading_cos"]
    assert all(array.type == pa.float64() for array in out.values())
    assert processor.generated_features() == ["heading_sin", "heading_cos"]


def test_nulls_stay_null() -> None:
    """A null angle gives null sine and cosine; the other rows are computed."""
    out = _compute([90.0, None, 0.0], "degrees")
    assert out["heading_sin"][1] is None
    assert out["heading_cos"][1] is None
    assert out["heading_sin"][0] == pytest.approx(1.0)
    assert out["heading_cos"][2] == pytest.approx(1.0)


def test_nan_and_infinite_give_nan() -> None:
    """NaN stays NaN; an infinite angle has no sine: NaN, without a numpy warning."""
    out = _compute([float("nan"), float("inf")], "radians")
    assert all(math.isnan(v) for v in out["heading_sin"] + out["heading_cos"])


def test_prefix_and_suffix() -> None:
    """``columns.prefix`` / ``suffix`` wrap the output names."""
    processor = AngleProcessor(
        "angle", {"columns": {"input": ["heading"], "prefix": "p_", "suffix": "_s"}, "unit": "degrees"}
    )
    assert processor.generated_features() == ["p_heading_sin_s", "p_heading_cos_s"]


def test_non_numeric_column_is_refused() -> None:
    """A string column stops with its type named."""
    processor = AngleProcessor("angle", {"columns": {"input": ["heading"]}, "unit": "degrees"})
    batch = pa.RecordBatch.from_arrays([pa.array(["north"])], names=["heading"])
    with pytest.raises(ValueError, match=r"\[angle\] column 'heading' has Arrow type string"):
        processor.compute_features(batch, {})
