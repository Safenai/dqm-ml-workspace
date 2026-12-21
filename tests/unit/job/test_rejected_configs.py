"""Settings that cannot work stop the job at startup, with a message naming the fix.

Each case is a full job config run through the job entry; the data file
does not exist, so a case passing the startup checks would fail on reading
it instead (the error is raised before any data is read).
"""

import logging
from pathlib import Path
from typing import Any

from dqm_ml_job.cli import run
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from tests.utils.seeds import get_test_seed

MISSING_DATA = "does_not_exist.parquet"


def _job(section: str, processor: dict[str, Any], data: str = MISSING_DATA, out: str = "out.parquet") -> dict[str, Any]:
    loader: dict[str, Any] = {"name": "d", "type": "parquet", "path": data, "id_column": "id"}
    if section == "gap":
        loader["split"] = {"by": "part", "values": ["p", "q"]}
    return {
        "compute": {"progress_bar": False, "seed": 42},
        "dataloaders": {"loaders": [loader]},
        section: {"outputs": {"path": out}, "processors": [{"name": "proc", **processor}]},
    }


def _gap(distance: dict[str, Any], summary: dict[str, Any] | None = None) -> dict[str, Any]:
    processor: dict[str, Any] = {"type": "domain_gap", "columns": {"input": ["emb"]}, "distance": distance}
    if summary is not None:
        processor["summary"] = summary
    return processor


def _custom(reference: list[dict[str, Any]] | None, inputs: list[str] | None = None) -> dict[str, Any]:
    processor: dict[str, Any] = {"type": "representativeness", "columns": {"input": inputs or ["x"]}}
    processor["distribution"] = "custom"
    if reference is not None:
        processor["reference"] = reference
    return processor


def _ref(column: str = "x", edges: list[Any] | None = None, counts: list[int] | None = None) -> dict[str, Any]:
    return {"column": column, "edges": edges or [0.0, 1.0, 2.0], "counts": counts or [3, 4]}


REJECTED: dict[str, tuple[str, dict[str, Any], str]] = {
    "diversity_unknown_metric": (
        "metrics",
        {"type": "diversity", "columns": {"input": ["x"]}, "metrics": ["simpson", "entropy"]},
        r"simpson.*gini.*shannon.*richness",
    ),
    "representativeness_unknown_metric": (
        "metrics",
        {"type": "representativeness", "columns": {"input": ["x"]}, "metrics": ["chi2"]},
        r"chi-square.*grte.*kolmogorov-smirnov.*shannon-entropy",
    ),
    "representativeness_unknown_distribution": (
        "metrics",
        {"type": "representativeness", "columns": {"input": ["x"]}, "distribution": "lognormal"},
        r"'normal'.*'uniform'.*'custom'",
    ),
    "custom_without_reference": (
        "metrics",
        _custom(None),
        r"\[proc\] distribution: custom requires 'reference'.*\{column, edges, counts\}",
    ),
    "reference_with_normal": (
        "metrics",
        {"type": "representativeness", "columns": {"input": ["x"]}, "reference": [_ref()]},
        r"\[proc\] 'reference' is only allowed with distribution: custom.*normal",
    ),
    "reference_lengths": (
        "metrics",
        _custom([_ref(counts=[1, 2, 3])]),
        r"\[proc\] reference of 'x'.*3 edges and 3 counts",
    ),
    "reference_edges_not_increasing": (
        "metrics",
        _custom([_ref(edges=[0.0, 2.0, 1.0])]),
        r"\[proc\] reference of 'x'.*strictly increasing.*2\.0 then 1\.0",
    ),
    "reference_negative_count": (
        "metrics",
        _custom([_ref(counts=[3, -1])]),
        r"reference\.0\.counts\.1[\s\S]*greater than or equal to 0",
    ),
    "reference_empty": (
        "metrics",
        _custom([_ref(counts=[0, 0])]),
        r"\[proc\] the reference histogram of 'x' is empty",
    ),
    "reference_duplicate_column": (
        "metrics",
        _custom([_ref(), _ref()]),
        r"\[proc\] 'reference' lists column\(s\) \['x'\] more than once",
    ),
    "reference_input_without_entry": (
        "metrics",
        _custom([_ref("x")], ["x", "brightnes"]),
        r"\[proc\] input column\(s\) 'brightnes' have no entry in 'reference'",
    ),
    "reference_input_closest_name": (
        "metrics",
        _custom([_ref("brightness")], ["brightnes"]),
        r"'brightnes' \(closest: 'brightness'\)",
    ),
    "reference_column_not_compared": (
        "metrics",
        _custom([_ref("x"), _ref("y")]),
        r"\[proc\] 'reference' has entries for column\(s\) \['y'\] that are not compared",
    ),
    "reference_edge_not_finite": (
        "metrics",
        _custom([_ref(edges=[0.0, 1.0, float("inf")])]),
        r"reference\.0\.edges\.2[\s\S]*finite",
    ),
    "custom_with_ks": (
        "metrics",
        {
            "type": "representativeness",
            "columns": {"input": ["x"]},
            "distribution": "custom",
            "reference": [_ref()],
            "metrics": ["chi-square", "kolmogorov-smirnov"],
        },
        r"\[proc\] 'kolmogorov-smirnov'.*reference.*chi-square.*grte.*shannon-entropy",
    ),
    "custom_with_ks_block": (
        "metrics",
        {
            "type": "representativeness",
            "columns": {"input": ["x"]},
            "distribution": "custom",
            "reference": [_ref()],
            "ks": {"sample_size": 100},
        },
        r"\[proc\] distribution: custom .*remove \['ks'\]",
    ),
    "custom_with_histogram": (
        "metrics",
        {**_custom([_ref()]), "histogram": {"bins": 5}},
        r"\[proc\] distribution: custom .*remove \['histogram'\]",
    ),
    "from_all_data_normal": (
        "metrics",
        {
            "type": "representativeness",
            "columns": {"input": ["x"]},
            "distribution": "normal",
            "mean_std_estimation": "from_all_data",
        },
        r"\[proc\] .*from_all_data.*not implemented.*user_provided",
    ),
    "from_all_data_uniform": (
        "metrics",
        {
            "type": "representativeness",
            "columns": {"input": ["x"]},
            "distribution": "uniform",
            "mean_std_estimation": "from_all_data",
        },
        r"\[proc\] .*from_all_data.*not implemented.*user_provided",
    ),
    "unknown_gap_metric": ("gap", _gap({"metric": "mmd"}), r"mmd_linear.*mmd_rbf"),
    "unknown_pad_evaluator": ("gap", _gap({"metric": "pad", "evaluator": "rmse"}), r"mse.*mae"),
    "store_embeddings_false_mmd_rbf": (
        "gap",
        _gap({"metric": "mmd_rbf"}, {"store_embeddings": False}),
        r"\[proc\] .*mmd_rbf.*store_embeddings",
    ),
    "store_embeddings_false_mmd_poly": (
        "gap",
        _gap({"metric": "mmd_poly"}, {"store_embeddings": False}),
        r"\[proc\] .*mmd_poly.*store_embeddings",
    ),
    "store_embeddings_false_pad": (
        "gap",
        _gap({"metric": "pad"}, {"store_embeddings": False}),
        r"\[proc\] .*pad.*store_embeddings",
    ),
    "collect_sum_outer_false_fid": (
        "gap",
        _gap({"metric": "fid"}, {"collect_sum_outer": False}),
        r"\[proc\] .*fid.*collect_sum_outer",
    ),
    "histogram_without_wasserstein": (
        "gap",
        _gap({"metric": "mmd_linear"}, {"histogram": {"bins": 8}}),
        r"\[proc\] .*summary.histogram.*wasserstein_1d",
    ),
}


@pytest.mark.parametrize("case", list(REJECTED))
def test_rejected_before_reading_data(case: str) -> None:
    """The job stops at startup with a message naming the accepted values or the fix."""
    section, processor, message = REJECTED[case]

    job = _job(section, processor)
    with pytest.raises(ValueError, match=message):
        run(job)


def _vectors(rng: np.random.Generator, n: int, shift: float) -> pa.Array:
    return pa.FixedSizeListArray.from_arrays(pa.array(rng.normal(shift, 1.0, n * 4).astype(np.float32)), 4)


@pytest.fixture
def gap_data(tmp_path: Path) -> Path:
    """An ``emb`` column shifted between parts ``p`` and ``q``."""
    rng = np.random.default_rng(get_test_seed())
    n = 60
    emb = pa.concat_arrays([_vectors(rng, n, 0.0), _vectors(rng, n, 0.7)])
    path = tmp_path / "gap.parquet"
    pq.write_table(pa.table({"id": list(range(2 * n)), "part": ["p"] * n + ["q"] * n, "emb": emb}), path)
    return path


def test_pad_evaluators_differ(gap_data: Path, tmp_path: Path) -> None:
    """``evaluator: mae`` and ``mse`` give different ``pad`` values."""
    values = {}
    for evaluator in ("mse", "mae"):
        out = tmp_path / f"delta_{evaluator}.parquet"
        run(_job("gap", _gap({"metric": "pad", "evaluator": evaluator}), str(gap_data), str(out)))
        values[evaluator] = pq.read_table(out).column("pad")[0].as_py()

    assert values["mse"] != values["mae"]


def test_gap_compute_device_warns(gap_data: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """``gap.compute.device`` does not stop the job: a warning says it has no effect, the gap runs on CPU."""
    out = tmp_path / "delta.parquet"
    job = _job("gap", _gap({"metric": "mmd_linear"}), str(gap_data), str(out))
    job["gap"]["compute"] = {"device": "cuda"}

    with caplog.at_level(logging.WARNING):
        run(job)

    assert pq.read_table(out).column("mmd_linear")[0].as_py() is not None
    assert any(
        "gap.compute.device" in r.getMessage() and "no effect" in r.getMessage() and "CPU" in r.getMessage()
        for r in caplog.records
    )


INTERFACE_PROCESSOR = {
    "features": {"type": "image_features", "columns": {"input": ["x"]}},
    "metrics": {"type": "completeness", "columns": {"input": ["x"]}},
    "gap": _gap({"metric": "mmd_linear"}),
}

UNREAD_INTERFACE_KEYS: dict[str, tuple[str, str, Any, str]] = {
    **{
        f"{itf}_compute_{key}": (itf, f"compute.{key}", value, rf"{itf}\.compute\.{key}: .*set compute\.{key}")
        for itf in ("features", "metrics", "gap")
        for key, value in (("log_level", "debug"), ("progress_bar", False))
    },
    **{
        f"{itf}_compute_max_memory": (itf, "compute.max_memory", "1GB", rf"{itf}\.compute\.max_memory: .*features")
        for itf in ("metrics", "gap")
    },
    **{
        f"{itf}_compute_device": (itf, "compute.device", "cpu", rf"{itf}\.compute\.device: no {itf} processor")
        for itf in ("metrics",)
    },
    **{
        f"{itf}_errors_{key}": (itf, f"errors.{path}", value, rf"{itf}\.errors\.{re_path}: ")
        for itf in ("metrics", "gap")
        for key, path, value, re_path in (
            ("images", "images.on_decode_failure", "fail_fast", r"images\.on_decode_failure"),
            ("max_failure_rate", "max_failure_rate", 0.1, r"max_failure_rate"),
        )
    },
    **{
        f"{itf}_errors_on_file_not_found": (
            itf,
            "errors.tabular.on_file_not_found",
            "silent_fail",
            rf"{itf}\.errors\.tabular\.on_file_not_found: .*set errors\.tabular\.on_file_not_found",
        )
        for itf in ("features", "metrics", "gap")
    },
    **{
        f"{itf}_errors_on_missing_column": (
            itf,
            "errors.tabular.on_missing_column",
            "silent_fail",
            rf"{itf}\.errors\.tabular\.on_missing_column: {itf} processors stop at startup",
        )
        for itf in ("features", "gap")
    },
    "gap_errors_default": ("gap", "errors.default", "fail_fast", r"gap\.errors\.default: "),
}


def _nested(path: str, value: Any) -> dict[str, Any]:
    head, _, rest = path.partition(".")
    return {head: _nested(rest, value) if rest else value}


@pytest.mark.parametrize("case", list(UNREAD_INTERFACE_KEYS))
def test_interface_keys_without_effect_are_rejected(case: str) -> None:
    """A key an interface block cannot apply stops the job, naming where to set it instead."""
    interface, path, value, message = UNREAD_INTERFACE_KEYS[case]
    config = _job(interface, INTERFACE_PROCESSOR[interface])
    block, _, key = path.partition(".")
    config[interface][block] = _nested(key, value)

    with pytest.raises(ValueError, match=message):
        run(config)
