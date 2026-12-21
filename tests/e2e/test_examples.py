"""Every configuration shipped in ``examples/config`` runs.

Each example runs through the CLI on the example data, with its outputs
written under ``tests/outputs`` instead of ``examples/outputs``. A run 2
example (one that reads the file written by another example) first runs
the example it depends on, once per test session.

The script of the Representativeness docs that prints a Distribution
histogram ("Getting the values") runs on an example's output, and its
values are accepted as a ``reference``.

``config_v2.yaml`` reads from S3 and asks for a GPU, so it is only
validated and its loaders and processors are built, without running.
An example that needs an optional package is skipped when it is missing.
"""

import importlib.util
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

from dqm_ml_job.cli import JobConfig, _init_dataloaders, _init_interfaces, _resolve_compute_config, execute
import pyarrow.parquet as pq
import pytest
import yaml

EXAMPLES_DIR = Path("examples/config")
EXAMPLE_OUTPUTS = "examples/outputs/"

BUILD_ONLY = {"config_v2"}
"""Examples that need S3 storage or a GPU: validated and built, not run."""

REQUIRES = {
    "pca_gap": "dqm_ml_encoders",
    "series_pca_gap": "dqm_ml_encoders",
    "tabular_gap": "dqm_ml_encoders",
    "text_hashing": "dqm_ml_encoders",
    "text_tokens": "dqm_ml_encoders",
    "tsne_apply": "dqm_ml_encoders",
    "text_embedding": "dqm_ml_pytorch",
}
"""Examples that need an optional package: skipped when it is not installed."""

DEPENDS_ON = {
    "scenario/completeness": "scenario/visual_features",
    "scenario/diversity": "scenario/visual_features",
    "scenario/representativeness": "scenario/visual_features",
}
"""Run 2 examples and the example whose output they read."""

INTERFACES = ("features", "metrics", "gap")


def _example_names() -> list[str]:
    return sorted(str(path.relative_to(EXAMPLES_DIR).with_suffix("")) for path in EXAMPLES_DIR.rglob("*.yaml"))


@pytest.fixture(scope="session")
def examples_run_dir(ensure_example_data: None, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The directory every example of the session writes to."""
    return tmp_path_factory.mktemp("examples")


def _load_example(name: str, run_dir: Path) -> str:
    """The example's YAML text, with its outputs moved under ``run_dir``."""
    text = (EXAMPLES_DIR / f"{name}.yaml").read_text()
    return text.replace(EXAMPLE_OUTPUTS, f"{run_dir.as_posix()}/")


def _declared_outputs(config: dict[str, Any]) -> list[str]:
    """The output paths of the features, metrics and gap interfaces."""
    paths = []
    for interface in INTERFACES:
        outputs = (config.get(interface) or {}).get("outputs") or {}
        if outputs.get("path"):
            paths.append(outputs["path"])
    return paths


def _assert_written(path_pattern: str) -> None:
    """At least one non-empty parquet file matches the declared output path."""
    path = Path(path_pattern)
    files = sorted(path.parent.glob(path.name.replace("{}", "*")))
    assert files, f"no output written at {path_pattern}"
    for file in files:
        assert pq.read_metadata(file).num_rows > 0, f"empty output {file}"


class _ExampleRunner:
    """Runs examples once per session, dependencies first."""

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir
        self.done: set[str] = set()

    def run(self, name: str) -> dict[str, Any]:
        if name in DEPENDS_ON:
            self.run(DEPENDS_ON[name])
        config_path = self.run_dir / "configs" / f"{name}.yaml"
        if name not in self.done:
            config_path.parent.mkdir(parents=True, exist_ok=True)
            config_path.write_text(_load_example(name, self.run_dir))
            execute(["-p", str(config_path)])
            self.done.add(name)
        loaded: dict[str, Any] = yaml.safe_load(config_path.read_text())
        return loaded


@pytest.fixture(scope="session")
def example_runner(examples_run_dir: Path) -> _ExampleRunner:
    """Shared runner, so a run 1 example runs once for all its run 2 examples."""
    return _ExampleRunner(examples_run_dir)


def _runnable_examples() -> list[Any]:
    """Every example but the build-only ones; those needing a missing package are skipped."""
    return [
        pytest.param(
            name,
            marks=pytest.mark.skipif(
                importlib.util.find_spec(REQUIRES[name]) is None, reason=f"needs {REQUIRES[name]}"
            ),
        )
        if name in REQUIRES
        else name
        for name in _example_names()
        if name not in BUILD_ONLY
    ]


@pytest.mark.parametrize("name", _runnable_examples())
def test_example_runs(example_runner: _ExampleRunner, name: str) -> None:
    """The example runs and writes every output it declares."""
    config = example_runner.run(name)

    for path in _declared_outputs(config):
        _assert_written(path)


@pytest.mark.parametrize("name", sorted(BUILD_ONLY))
def test_example_builds(examples_run_dir: Path, name: str) -> None:
    """The example is valid and its loaders and processors are built."""
    config = yaml.safe_load(_load_example(name, examples_run_dir))

    validated = JobConfig.model_validate(config)
    loaders = _init_dataloaders(validated, _resolve_compute_config(validated))
    processors, _ = _init_interfaces(validated)

    assert loaders
    assert processors


REPRESENTATIVENESS_DOCS = Path("docs/metrics/representativeness.md")


def _reference_snippet() -> str:
    """The first ``python`` block under the "Getting the values" heading of the Representativeness docs."""
    text = REPRESENTATIVENESS_DOCS.read_text()
    heading = re.search(r"^#+ Getting the values$", text, flags=re.MULTILINE)
    assert heading, f"no 'Getting the values' heading in {REPRESENTATIVENESS_DOCS}"
    block = re.search(r"^```python\n(.*?)^```", text[heading.end() :], flags=re.MULTILINE | re.DOTALL)
    assert block, f"no python block under 'Getting the values' in {REPRESENTATIVENESS_DOCS}"
    return block.group(1)


def test_reference_snippet_pastes_as_reference(example_runner: _ExampleRunner, tmp_path: Path) -> None:
    """The docs script prints edges and counts that ``distribution: custom`` accepts under ``reference``."""
    produced = example_runner.run("distribution_reference")
    metrics_file = produced["metrics"]["outputs"]["path"]
    script = tmp_path / "get_reference.py"
    script.write_text(_reference_snippet())

    printed = subprocess.run(
        [sys.executable, "-I", str(script), metrics_file, "train", "contrast"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    values: dict[str, Any] = {}
    for line in printed[:2]:
        values.update(yaml.safe_load(line))
    assert set(values) == {"edges", "counts"}

    loader = dict(produced["dataloaders"]["loaders"][0])
    loader.update(name="test", filters=[{"column": "sample_type", "values": ["test"]}])
    out = tmp_path / "custom.parquet"
    config = {
        "dataloaders": {"loaders": [loader]},
        "metrics": {
            "outputs": {"path": str(out)},
            "processors": [
                {
                    "name": "conformance",
                    "type": "representativeness",
                    "columns": {"input": ["contrast"]},
                    "distribution": "custom",
                    "reference": [{"column": "contrast", **values}],
                }
            ],
        },
    }
    config_path = tmp_path / "custom.yaml"
    config_path.write_text(yaml.safe_dump(config))
    execute(["-p", str(config_path)])

    row = pq.read_table(out).to_pylist()[0]
    for metric in ("chi-square_p_value", "grte_grte_value", "shannon-entropy_entropy"):
        assert f"contrast_{metric}" in row
