"""What ``total-variation`` measures: the share of the values to move to match the reference.

Checked against values known by hand, on reference histograms (custom mode)
and on a theoretical target.
"""

from typing import Any

from dqm_ml_core.metrics.representativeness import RepresentativenessProcessor
from dqm_ml_core.models.processors import RepresentativenessProcessorConfig
import numpy as np
import pyarrow as pa
import pytest
from tests.utils.seeds import get_test_seed

_EDGES = [0.0, 1.0, 2.0, 3.0, 4.0]


def _values(counts: list[int]) -> pa.Array:
    """Values in the middle of the bins of ``_EDGES``, ``counts[i]`` in bin ``i``."""
    return pa.array(np.repeat([0.5, 1.5, 2.5, 3.5], counts), type=pa.float64())


def _score(observed: list[int], reference: list[int], metrics: list[str] | None = None) -> dict[str, Any]:
    """Compare a column with a reference histogram on ``_EDGES``."""
    proc = RepresentativenessProcessor(
        name="repr",
        config={
            "columns": {"input": ["x"]},
            "distribution": "custom",
            "reference": [{"column": "x", "edges": _EDGES, "counts": reference}],
            "metrics": metrics or ["total-variation"],
        },
    )
    return proc.compute(proc.compute_batch_metric({"x": _values(observed)}))


@pytest.mark.parametrize(
    ("observed", "reference", "expected"),
    [
        ([10, 20, 30, 40], [1, 2, 3, 4], 0.0),
        ([25, 25, 25, 25], [50, 50, 0, 0], 0.5),
        ([50, 50, 0, 0], [0, 0, 50, 50], 1.0),
        ([14, 20, 30, 36], [10, 20, 30, 40], 0.04),
    ],
    ids=["same shares", "half", "nothing in common", "4 values in 100"],
)
def test_share_of_the_values_to_move(observed: list[int], reference: list[int], expected: float) -> None:
    """The value is the share that is known by hand, whatever the total of the reference."""
    assert _score(observed, reference)["x_total-variation_value"] == pytest.approx(expected)


def test_it_sees_which_bin_holds_which_share() -> None:
    """Reversed shares have the same entropy, so GRTE is 1; the total variation gives the size of the difference."""
    result = _score([60, 25, 10, 5], [5, 10, 25, 60], metrics=["grte", "total-variation"])
    assert result["x_grte_grte_value"] == pytest.approx(1.0)
    assert result["x_total-variation_value"] == pytest.approx(0.7)


def test_it_does_not_grow_with_the_number_of_values() -> None:
    """A hundred times more rows with the same shares: the p-value collapses, the size of the difference stays."""
    metrics = ["chi-square", "total-variation"]
    small, large = (_score([27 * n, 25 * n, 25 * n, 23 * n], [1, 1, 1, 1], metrics) for n in (1, 100))
    assert small["x_chi-square_p_value"] > 0.05 > large["x_chi-square_p_value"]
    assert small["x_total-variation_value"] == pytest.approx(large["x_total-variation_value"]) == pytest.approx(0.02)


def test_against_a_theoretical_target() -> None:
    """Data that follow the target score near 0, shifted data score higher; the column is announced."""
    rng = np.random.default_rng(get_test_seed())
    scores = {}
    for name, mean in (("follows", 0.0), ("shifted", 1.0)):
        proc = RepresentativenessProcessor(
            name="repr",
            config={
                "columns": {"input": ["x"]},
                "distribution": "normal",
                "mean_std_estimation": "user_provided",
                "distribution_params": [{"column": "x", "mean": 0.0, "std": 1.0}],
                "metrics": ["total-variation"],
            },
        )
        result = proc.compute(proc.compute_batch_metric({"x": pa.array(rng.normal(mean, 1.0, 20_000))}))
        assert proc.generated_metrics() == ["x_total-variation_value"]
        scores[name] = result["x_total-variation_value"]
    assert scores["follows"] < 0.02
    assert scores["shifted"] > 0.3


def test_it_is_not_computed_by_default() -> None:
    """The default metrics, and so the default output, do not change."""
    custom = {"distribution": "custom", "reference": [{"column": "x", "edges": _EDGES, "counts": [1, 1, 1, 1]}]}
    for extra in ({}, custom):
        config = RepresentativenessProcessorConfig.model_validate({"name": "r", "columns": {"input": ["x"]}, **extra})
        assert "total-variation" not in config.metrics
