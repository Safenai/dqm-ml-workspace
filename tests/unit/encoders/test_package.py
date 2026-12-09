"""Smoke tests for the dqm-ml-encoders package."""

from importlib import metadata
import re

import dqm_ml_encoders


def test_package_imports() -> None:
    """The package imports and exposes a public API list."""
    assert isinstance(dqm_ml_encoders.__all__, list)


def _name(requirement: str) -> str:
    return re.split(r"[\s;<>=!~\[]", requirement, maxsplit=1)[0]


def test_distribution_dependencies() -> None:
    """The package installs every encoder's library; it has no extras."""
    requires = metadata.requires("dqm-ml-encoders") or []
    assert not [r for r in requires if "extra ==" in r]
    assert sorted(_name(r) for r in requires) == ["dqm-ml-core", "numpy", "openTSNE", "scikit-learn", "tokenizers"]
