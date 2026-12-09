"""Smoke tests for the dqm-ml-pytorch package."""

from importlib import metadata
import re


def _name(requirement: str) -> str:
    return re.split(r"[\s;<>=!~\[]", requirement, maxsplit=1)[0]


def test_distribution_dependencies() -> None:
    """The package depends on sentence-transformers, below its next major version."""
    requires = metadata.requires("dqm-ml-pytorch") or []
    assert sorted(_name(r) for r in requires) == [
        "dqm-ml-core",
        "scikit-learn",
        "sentence-transformers",
        "torch",
        "torchvision",
    ]
    (sentence,) = [r for r in requires if _name(r) == "sentence-transformers"]
    assert "<7" in sentence
