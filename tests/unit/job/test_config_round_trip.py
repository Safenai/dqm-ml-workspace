"""The job builds every component with the settings the user wrote.

The job validates the configuration, then rebuilds each loader, processor
and output writer from it. Each test sets the optional blocks of one
component type, builds the job components through the job's builders and
checks that the built component holds the same settings.
"""

from pathlib import Path
from typing import Any

from dqm_ml_core.models.config import JobConfig
from dqm_ml_core.models.processors import ProcessorConfig
from dqm_ml_job.cli import _init_dataloaders, _init_interfaces, _resolve_compute_config
from pydantic import TypeAdapter
import pytest
from tests.utils.tokenizers import write_wordpiece
from tests.utils.tsne_maps import build_map, clustered_rows, save_map

PROCESSOR_ADAPTER: TypeAdapter[Any] = TypeAdapter(ProcessorConfig)

FULL_COLUMNS = {
    "input": ["a", "b*"],
    "exclude": ["b_skip"],
    "rename": [{"from": "a", "to": "a_renamed"}],
    "prefix": "pre_",
    "suffix": "_suf",
}
"""A ``columns`` block with every key set."""


def _processors(tokenizer: str, tsne_map: str = "map.pkl") -> list[tuple[str, dict[str, Any]]]:
    """One configuration per processor type, as (interface, processor)."""
    return [
        ("features", {"name": "visual", "type": "image_features", "features": ["contrast", "blur"], "batch_size": 8}),
        (
            "features",
            {
                "name": "embedding",
                "type": "image_embedding",
                "model": {"arch": "resnet18", "n_layer_feature": -2, "device": "cpu"},
                "infer": {"batch_size": 4, "width": 20, "height": 20},
            },
        ),
        ("features", {"name": "project", "type": "pca", "encoder": {"mean": [0.0], "components": [[1.0]]}}),
        (
            "features",
            {"name": "tokens", "type": "text_tokens", "tokenizer": tokenizer, "mode": "sqrt_frequency"},
        ),
        (
            "features",
            {
                "name": "hashed",
                "type": "text_hashing",
                "n_features": 16,
                "analyzer": "char_wb",
                "ngram_range": (2, 3),
                "norm": None,
                "alternate_sign": False,
                "lowercase": False,
                "binary": True,
            },
        ),
        ("features", {"name": "meaning", "type": "text_embedding", "model": "antoinelouis/french-me5-small"}),
        ("features", {"name": "map", "type": "tsne", "encoder": {"path": tsne_map}, "transform": {"k": 10}}),
        ("features", {"name": "turn", "type": "angle", "unit": "radians"}),
        ("features", {"name": "summary", "type": "series_features", "features": ["statistics", "integral"]}),
        (
            "features",
            {
                "name": "spectrum",
                "type": "fourier",
                "detrend": "none",
                "taper": "none",
                "values": "log_power",
                "keep": {"first": 4},
            },
        ),
        ("metrics", {"name": "completeness", "type": "completeness"}),
        ("metrics", {"name": "representativeness", "type": "representativeness", "distribution": "normal"}),
        ("metrics", {"name": "diversity", "type": "diversity"}),
        (
            "metrics",
            {
                "name": "distribution",
                "type": "distribution",
                "histogram": {"bins": 5, "ranges": [{"column": "a", "min": 0.0, "max": 1.0}]},
            },
        ),
        (
            "metrics",
            {
                "name": "distribution_edges",
                "type": "distribution",
                "histogram": {"ranges": [{"column": "a", "edges": [0.0, 0.2, 1.0]}]},
            },
        ),
        ("gap", {"name": "gap", "type": "domain_gap", "distance": {"metric": "cmd"}}),
    ]


def _single_input(columns: dict[str, Any]) -> dict[str, Any]:
    """The full ``columns`` block with one literal input (encoders take one column)."""
    return {**columns, "input": ["a"], "exclude": None}


SINGLE_INPUT_TYPES = {"pca", "text_tokens", "text_hashing", "text_embedding", "tsne", "fourier", "domain_gap"}
AFFIX_TYPES = {"image_features", "image_embedding", "angle", "series_features"}
"""The processors applying ``prefix`` / ``suffix`` (the others reject them)."""


def _columns_for(processor_type: str) -> dict[str, Any]:
    """Every ``columns`` key the processor type accepts."""
    columns = _single_input(FULL_COLUMNS) if processor_type in SINGLE_INPUT_TYPES else dict(FULL_COLUMNS)
    if processor_type not in AFFIX_TYPES:
        columns = {k: v for k, v in columns.items() if k not in ("prefix", "suffix")}
    return columns


@pytest.fixture(scope="module")
def tsne_map(tmp_path_factory: pytest.TempPathFactory) -> str:
    """A small pickled openTSNE map."""
    return str(save_map(build_map(clustered_rows()), tmp_path_factory.mktemp("tsne") / "map.pkl"))


@pytest.fixture
def tokenizer_path(tmp_path: Path) -> str:
    """A small WordPiece tokenizer file."""
    return str(write_wordpiece(tmp_path / "tokenizer.json", truncate=False))


def _job_with(interface: str, processor: dict[str, Any]) -> dict[str, Any]:
    job: dict[str, Any] = {
        "dataloaders": {"loaders": [{"name": "data", "type": "parquet", "path": "data.parquet"}]},
        interface: {"processors": [processor]},
    }
    if processor["type"] == "distribution":
        job[interface]["outputs"] = {"path": "metrics.parquet"}
    return job


@pytest.mark.parametrize("index", range(len(_processors("tokenizer.json"))))
def test_processor_keeps_its_settings(tokenizer_path: str, tsne_map: str, index: int) -> None:
    """A processor with every ``columns`` key it accepts (``rename`` included) is built as written."""
    interface, processor = _processors(tokenizer_path, tsne_map)[index]
    processor = {**processor, "columns": _columns_for(processor["type"])}
    validated = JobConfig.model_validate(_job_with(interface, processor))
    expected = getattr(validated, interface).processors[0]

    built, _ = _init_interfaces(validated)

    component = built[interface][processor["name"]]
    assert PROCESSOR_ADAPTER.validate_python(component.config) == expected
    assert component.columns_config == expected.columns


def test_processor_types_all_covered(tokenizer_path: str) -> None:
    """The cases above cover every processor type the configuration accepts."""
    covered = {p["type"] for _, p in _processors(tokenizer_path)}
    accepted = {
        model.model_fields["type"].annotation.__args__[0]
        for model in ProcessorConfig.__origin__.__args__  # type: ignore[attr-defined]
    }
    assert covered == accepted


LOADER_OPTIONS: dict[str, Any] = {
    "id_column": "id",
    "batch_size": 123,
    "filters": [{"column": "kind", "values": ["x", "y"]}],
    "decoders": [{"column": "image_path", "type": "image", "prefix": "images/", "mode": "L"}],
    "split": {"by": "split", "values": ["train", "test"], "exclude": ["drop"]},
    "transform": [{"column": "label", "to_type": "str", "in_place": True}],
    "storage": {"type": "local"},
}
"""Every optional loader key."""


@pytest.mark.parametrize("loader_type", ["parquet", "csv"])
def test_loader_keeps_its_settings(loader_type: str) -> None:
    """A loader with every optional key set is built as written."""
    config = {"dataloaders": {"loaders": [{"name": "data", "type": loader_type, "path": "d", **LOADER_OPTIONS}]}}
    validated = JobConfig.model_validate(config)
    expected = validated.dataloaders.loaders[0]

    loader = _init_dataloaders(validated, _resolve_compute_config(validated))["data"]

    assert loader.path == expected.path
    assert loader.id_column == expected.id_column
    assert loader.split == expected.split
    assert loader.filters_dict == {f.column: f.values for f in expected.filters or []}
    assert [dict(s) for s in loader.decoders] == [s.model_dump() for s in expected.decoders or []]
    assert [dict(t) for t in loader.transforms] == [t.model_dump() for t in expected.transform or []]


S3_STORAGE: dict[str, Any] = {
    "type": "s3",
    "bucket": "bucket",
    "endpoint": "http://localhost:9000",
    "access_key": "key",
    "secret_key": "secret",
}
"""An S3 storage block (the S3 client is created, no request is sent)."""


@pytest.mark.parametrize(
    ("interface", "outputs"),
    [
        ("features", {"path": "f_{}.parquet", "include": ["a*"], "exclude": ["a_skip"]}),
        ("metrics", {"path": "m.parquet"}),
        ("gap", {"path": "g.parquet", "pairwise": False}),
    ],
)
def test_output_writer_keeps_its_settings(interface: str, outputs: dict[str, Any]) -> None:
    """An output writer is built with the path and column selection written."""
    processor = dict(next(p for kind, p in _processors("unused") if kind == interface))
    processor["columns"] = {"input": ["a"]}
    config = _job_with(interface, processor)
    config[interface]["outputs"] = outputs
    config[interface]["storage"] = S3_STORAGE
    validated = JobConfig.model_validate(config)

    _, writers = _init_interfaces(validated)

    writer = writers["delta" if interface == "gap" else interface]
    assert writer.path_pattern == outputs["path"]
    assert writer.columns == outputs.get("include", [])
    assert writer.exclude == outputs.get("exclude", [])
    assert writer.bucket_name == S3_STORAGE["bucket"]
    assert writer.s3_filesystem is not None


def test_processors_get_no_storage(tokenizer_path: str, tsne_map: str) -> None:
    """With root and interface storage set, every processor is built from its own settings only."""
    config: dict[str, Any] = {
        "dataloaders": {"loaders": [{"name": "data", "type": "parquet", "path": "data.parquet"}]},
        "storage": {"type": "local"},
    }
    for interface, processor in _processors(tokenizer_path, tsne_map):
        columns = {"input": ["a"]}
        block = config.setdefault(interface, {"storage": {"type": "local"}, "processors": []})
        block["processors"].append({**processor, "columns": columns})
    config["metrics"]["outputs"] = {"path": "metrics.parquet"}
    validated = JobConfig.model_validate(config)

    built, _ = _init_interfaces(validated)

    for interface_processors in built.values():
        for component in interface_processors.values():
            assert "storage" not in component.config
            assert PROCESSOR_ADAPTER.validate_python(component.config).name == component.name
