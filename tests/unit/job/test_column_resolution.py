"""One column resolution for every processor: ``input`` (names and patterns), then ``exclude``.

``input: ["x_*"]`` with ``exclude: ["x_b"]`` gives the same result as
``input: ["x_a", "x_c"]``, whatever the processor. Processors that read one
column (encoders, ``domain_gap`` except ``cmd``) fail when the
resolution leaves another count, listing what remained. An ``exclude``
removing a name written in ``input`` logs a warning naming it.
"""

from collections.abc import Callable
import logging
from pathlib import Path
from typing import Any

from dqm_ml_core.models.config import JobConfig
from dqm_ml_job.cli import _init_interfaces, run
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from tests.utils.images import jpeg_bytes
from tests.utils.seeds import get_test_seed
from tests.utils.tokenizers import write_wordpiece

ROWS = 80
WIDTH = 4
WORDS = ["the", "cat", "dog", "sat", "on", "mat", "a", "ran", "big"]


def _texts(rng: np.random.Generator) -> list[str]:
    return [" ".join(rng.choice(WORDS, size=4)) for _ in range(ROWS)]


def _vectors(rng: np.random.Generator, shift: float) -> pa.Array:
    flat = pa.array((rng.normal(shift, 1.0, ROWS * WIDTH)).astype(np.float32))
    return pa.FixedSizeListArray.from_arrays(flat, WIDTH)


@pytest.fixture(scope="module")
def data(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Three columns of each kind (``num_``, ``vec_``, ``txt_``, ``img_`` + ``a``/``b``/``c``), split in two parts."""
    rng = np.random.default_rng(get_test_seed())
    columns: dict[str, Any] = {"id": list(range(ROWS)), "part": ["p", "q"] * (ROWS // 2)}
    for i, suffix in enumerate("abc"):
        columns[f"num_{suffix}"] = rng.normal(i, 1.0, ROWS)
        columns[f"vec_{suffix}"] = _vectors(rng, float(i))
        columns[f"txt_{suffix}"] = _texts(rng)
        columns[f"img_{suffix}"] = pa.array([jpeg_bytes(seed=100 * i + r, size=16) for r in range(ROWS)])
    path = tmp_path_factory.mktemp("columns") / "data.parquet"
    pq.write_table(pa.table(columns), path)
    return path


def _loader(data: Path) -> dict[str, Any]:
    return {
        "name": "d",
        "type": "parquet",
        "path": str(data),
        "batch_size": 40,
        "id_column": "id",
        "split": {"by": "part", "values": ["p", "q"]},
    }


@pytest.fixture(scope="module")
def tokenizer(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A WordPiece ``tokenizer.json``."""
    return write_wordpiece(tmp_path_factory.mktemp("tokenizer") / "tokenizer.json", truncate=False)


@pytest.fixture(scope="module")
def workdir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A folder for the files the encoders name (never read: the checks fail first)."""
    return tmp_path_factory.mktemp("encoders")


def _reference(*columns: str) -> list[dict[str, Any]]:
    """Reference histograms of ``distribution: custom`` for ``columns`` (10 bins from -4 to 6)."""
    edges = np.linspace(-4.0, 6.0, 11).tolist()
    return [{"column": c, "edges": edges, "counts": [1, 2, 4, 8, 16, 16, 8, 4, 2, 1]} for c in columns]


Builder = Callable[[Path, Path], dict[str, Any]]
"""Processor settings (without ``columns``) from a work folder and the tokenizer."""

MULTI: dict[str, tuple[str, str, Builder]] = {
    "completeness": ("metrics", "num", lambda f, t: {"type": "completeness"}),
    "diversity": ("metrics", "num", lambda f, t: {"type": "diversity", "metrics": ["richness"]}),
    "representativeness_normal": (
        "metrics",
        "num",
        lambda f, t: {"type": "representativeness", "distribution": "normal", "metrics": ["chi-square"]},
    ),
    "representativeness_custom": (
        "metrics",
        "num",
        lambda f, t: {
            "type": "representativeness",
            "distribution": "custom",
            "reference": _reference("num_a", "num_c"),
        },
    ),
    "distribution": (
        "metrics",
        "num",
        lambda f, t: {
            "type": "distribution",
            "histogram": {
                "bins": 10,
                "ranges": [{"column": c, "min": -4.0, "max": 6.0} for c in ("num_a", "num_c")],
            },
        },
    ),
    "image_features": ("features", "img", lambda f, t: {"type": "image_features", "features": ["luminosity"]}),
    "features_embeddings": (
        "features",
        "img",
        lambda f, t: {
            "type": "features_embeddings",
            "model": {"arch": "resnet18", "device": "cpu"},
            "infer": {"batch_size": 40, "width": 32, "height": 32},
        },
    ),
    "domain_gap_cmd": ("gap", "vec", lambda f, t: {"type": "domain_gap", "distance": {"metric": "cmd"}}),
}
"""Processors reading several columns: ``x_*`` minus ``x_b`` must equal ``[x_a, x_c]``."""

SINGLE: dict[str, tuple[str, str, Builder]] = {
    "domain_gap_mmd_linear": ("gap", "vec", lambda f, t: {"type": "domain_gap", "distance": {"metric": "mmd_linear"}}),
}
"""Processors reading one column: ``x_*`` minus ``x_b``, ``x_c`` must equal ``[x_a]``."""

ENCODERS: dict[str, tuple[str, str, Builder]] = {
    "pca": (
        "features",
        "vec",
        lambda f, t: {"type": "pca", "encoder": {"mean": [0.0] * WIDTH, "components": [[1.0] + [0.0] * (WIDTH - 1)]}},
    ),
    "tsne": (
        "features",
        "vec",
        lambda f, t: {"type": "tsne", "encoder": {"path": str(f / "map.pkl")}},
    ),
    "text_tokens": ("features", "txt", lambda f, t: {"type": "text_tokens", "tokenizer": str(t)}),
    "text_hashing": ("features", "txt", lambda f, t: {"type": "text_hashing", "n_features": 8}),
}
"""Encoders: they write one column named after the processor, so ``exclude`` does not apply."""

POSITIONAL = ("pca", "tsne")
"""Encoders whose parameters follow the order of ``columns.input``: column names only."""

OUTPUT_FILE = {"features": "features_{}.parquet", "metrics": "metrics.parquet", "gap": "delta.parquet"}


def _job(data: Path, out: Path, section: str, settings: dict[str, Any], columns: dict[str, Any]) -> dict[str, Any]:
    processor = {"name": "proc", **settings, "columns": columns}
    outputs: dict[str, Any] = {"path": str(out / OUTPUT_FILE[section])}
    if section == "features":
        # Unset, the features output copies every column read: a pattern reads them all.
        outputs["include"] = ["part"]
    return {
        "compute": {"progress_bar": False, "threads": 1, "seed": 42},
        "dataloaders": {"loaders": [_loader(data)]},
        section: {"outputs": outputs, "processors": [processor]},
    }


def _outputs(out: Path) -> dict[str, pa.Table]:
    return {path.name: pq.read_table(path) for path in sorted(out.glob("*.parquet"))}


def _same_result(
    case: tuple[str, str, Builder], workdir: Path, tokenizer: Path, data: Path, tmp_path: Path, excluded: list[str]
) -> None:
    section, kind, build = case
    settings = build(workdir, tokenizer)
    kept = [f"{kind}_{s}" for s in "abc" if f"{kind}_{s}" not in excluded]
    results = []
    for label, columns in (
        ("pattern", {"input": [f"{kind}_*"], "exclude": excluded}),
        ("literal", {"input": kept}),
    ):
        out = tmp_path / label
        run(_job(data, out, section, settings, columns))
        results.append(_outputs(out))

    pattern, literal = results
    assert pattern.keys() == literal.keys()
    assert pattern
    for name, table in pattern.items():
        assert table.equals(literal[name]), name


@pytest.mark.parametrize("processor", list(MULTI))
def test_pattern_minus_exclude_equals_the_listed_columns(
    processor: str, workdir: Path, tokenizer: Path, data: Path, tmp_path: Path
) -> None:
    """``input: ["x_*"]`` and ``exclude: ["x_b"]`` give the result of ``input: ["x_a", "x_c"]``."""
    kind = MULTI[processor][1]
    _same_result(MULTI[processor], workdir, tokenizer, data, tmp_path, [f"{kind}_b"])


@pytest.mark.parametrize("processor", list(SINGLE))
def test_one_column_processors_resolve_pattern_minus_exclude(
    processor: str, workdir: Path, tokenizer: Path, data: Path, tmp_path: Path
) -> None:
    """``input: ["x_*"]`` and ``exclude: ["x_b", "x_c"]`` give the result of ``input: ["x_a"]``."""
    kind = SINGLE[processor][1]
    _same_result(SINGLE[processor], workdir, tokenizer, data, tmp_path, [f"{kind}_b", f"{kind}_c"])


@pytest.mark.parametrize("processor", list(SINGLE))
def test_one_column_processors_reject_two_remaining(
    processor: str, workdir: Path, tokenizer: Path, data: Path, tmp_path: Path
) -> None:
    """Two columns left after ``exclude``: the error lists them."""
    section, kind, build = SINGLE[processor]
    columns = {"input": [f"{kind}_*"], "exclude": [f"{kind}_b"]}

    job = _job(data, tmp_path, section, build(workdir, tokenizer), columns)
    with pytest.raises(ValueError, match=rf"\[proc\].*one.*column.*{kind}_a.*{kind}_c"):
        run(job)


@pytest.mark.parametrize("processor", list(ENCODERS))
def test_encoders_reject_exclude(processor: str, workdir: Path, tokenizer: Path, data: Path, tmp_path: Path) -> None:
    """``columns.exclude`` on an encoder stops the job at startup: its output is the processor's name."""
    section, kind, build = ENCODERS[processor]
    columns = {"input": [f"{kind}_a"], "exclude": [f"{kind}_b"]}

    job = _job(data, tmp_path, section, build(workdir, tokenizer), columns)
    with pytest.raises(ValueError, match=r"\[proc\] columns.exclude does not apply"):
        run(job)


@pytest.mark.parametrize("processor", POSITIONAL)
def test_positional_encoders_reject_patterns(
    processor: str, workdir: Path, tokenizer: Path, data: Path, tmp_path: Path
) -> None:
    """A pattern in ``columns.input`` of ``pca`` or ``tsne`` stops the job: the parameters are positional."""
    section, kind, build = ENCODERS[processor]

    job = _job(data, tmp_path, section, build(workdir, tokenizer), {"input": [f"{kind}_*"]})
    with pytest.raises(ValueError, match=rf"\[proc\] columns.input \['{kind}_\*'\] is a pattern"):
        run(job)


@pytest.mark.parametrize("processor", [*MULTI, *SINGLE])
def test_excluding_a_listed_column_warns(
    processor: str, workdir: Path, tokenizer: Path, data: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """``exclude`` removing a column written in ``input`` logs a warning naming it."""
    section, kind, build = {**MULTI, **SINGLE}[processor]
    listed = [f"{kind}_a", f"{kind}_b"] if processor in MULTI else [f"{kind}_b"]
    columns = {"input": listed, "exclude": [f"{kind}_b"]}
    config = _job(data, Path("unused"), section, build(workdir, tokenizer), columns)

    with caplog.at_level(logging.WARNING):
        _init_interfaces(JobConfig.model_validate(config))

    assert any(f"{kind}_b" in r.getMessage() and "exclude" in r.getMessage() for r in caplog.records)


def test_completeness_reports_only_its_columns(data: Path, tmp_path: Path) -> None:
    """Next to another metric reading ``num_b``, ``completeness`` on ``num_a`` reports ``num_a`` only."""
    out = tmp_path / "metrics.parquet"
    config = _job(data, tmp_path, "metrics", {"type": "completeness"}, {"input": ["num_a"]})
    # Runs first: its selected column is then in the batch features handed to completeness.
    config["metrics"]["processors"].insert(
        0, {"name": "div", "type": "diversity", "metrics": ["richness"], "columns": {"input": ["num_b"]}}
    )

    run(config)

    names = pq.read_table(out).column_names
    assert "completeness_num_a" in names
    assert not [
        n for n in names if n.startswith("completeness_") and n not in ("completeness_num_a", "completeness_overall")
    ]


@pytest.mark.parametrize(
    ("reference", "message"),
    [
        (["num_a", "num_c"], r"\[proc\] column\(s\) \['num_b'\] not found in the reference"),
        (["num_a", "num_b", "num_c", "num_d"], r"\[proc\] the reference has entries for column\(s\) \['num_d'\]"),
    ],
    ids=["resolved_column_without_entry", "entry_matching_no_column"],
)
def test_custom_reference_checked_against_resolved_columns(
    data: Path, tmp_path: Path, reference: list[str], message: str
) -> None:
    """With a pattern, the reference columns are checked against the resolved columns on the first batch."""
    settings = {"type": "representativeness", "distribution": "custom", "reference": _reference(*reference)}

    job = _job(data, tmp_path, "metrics", settings, {"input": ["num_*"]})
    with pytest.raises(ValueError, match=message):
        run(job)
