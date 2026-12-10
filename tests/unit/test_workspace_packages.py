"""Every workspace package is listed wherever packages are built, published or checked.

A package added under ``packages/`` must also be added to the publish
workflows, the packaging scripts, the build tasks and the nox coverage and
type-check lists. This test fails when one of them is forgotten.
"""

from pathlib import Path
import re

import pytest

ROOT = Path(__file__).resolve().parents[2]
PACKAGES = sorted(p.name for p in (ROOT / "packages").iterdir() if (p / "pyproject.toml").exists())
META = "dqm-ml"

# Known omissions, with the reason.
EXCEPTIONS: dict[str, set[str]] = {
    # The metapackage is installed through its extras in utils.sh, not through a variable.
    "scripts/packaging/test_pypi_release.sh": {META},
    "scripts/packaging/test_testpypi_prerelease.sh": {META},
}


def _read(relative: str) -> str:
    return (ROOT / relative).read_text()


def _built_by_workflow(relative: str) -> set[str]:
    return set(re.findall(r"uv build packages/([\w-]+)", _read(relative)))


def _shell_variables(relative: str) -> set[str]:
    text = _read(relative)
    names = set(re.findall(r'^[A-Z_]+="(dqm-ml[\w-]*)"', text, flags=re.MULTILINE))
    if re.search(r"(?<![\w-])dqm-ml(?![\w-])", text):
        names.add(META)
    return names


def _nox_coverage() -> set[str]:
    return set(re.findall(r"--cov=packages/([\w-]+)/src", _read("noxfile.py")))


def _nox_mypy() -> set[str]:
    return set(re.findall(r'"mypy", "packages/([\w-]+)"', _read("noxfile.py")))


def _packaging_fixtures() -> set[str]:
    text = _read("tests/fixtures/packaging_fixtures.py")
    return set(re.findall(r'^    "([\w-]+)": "[\w*-]+\.whl"', text, re.MULTILINE))


LISTINGS = {
    ".github/workflows/publish.yml": lambda: _built_by_workflow(".github/workflows/publish.yml"),
    ".github/workflows/publish-test.yml": lambda: _built_by_workflow(".github/workflows/publish-test.yml"),
    "scripts/packaging/test_local.sh": lambda: _shell_variables("scripts/packaging/test_local.sh"),
    "scripts/packaging/test_pypi_release.sh": lambda: _shell_variables("scripts/packaging/test_pypi_release.sh"),
    "scripts/packaging/test_testpypi_prerelease.sh": lambda: _shell_variables(
        "scripts/packaging/test_testpypi_prerelease.sh"
    ),
    "noxfile.py (coverage)": _nox_coverage,
    "noxfile.py (mypy)": _nox_mypy,
    "tests/fixtures/packaging_fixtures.py": _packaging_fixtures,
}


def test_packages_found() -> None:
    """The workspace has its known packages, so the listing checks are not vacuous."""
    assert {"dqm-ml", "dqm-ml-core", "dqm-ml-job"} <= set(PACKAGES)


@pytest.mark.parametrize("listing", sorted(LISTINGS))
def test_every_package_is_listed(listing: str) -> None:
    """Each package under ``packages/`` appears in the listing, unless it is a known exception."""
    expected = set(PACKAGES) - EXCEPTIONS.get(listing, set())
    missing = sorted(expected - LISTINGS[listing]())
    assert not missing, f"{listing} does not list {missing}"
