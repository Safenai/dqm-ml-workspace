"""Unit tests for the job CLI component initialization.

This module contains tests that verify the unknown-type error of
``_init_components_from_list``: a removed or misspelled processor
type fails with a closest-match suggestion when one exists, and
without a misleading hint when nothing is close.
"""

from dqm_ml_job.cli import _init_components_from_list
import pytest


def test_unknown_type_suggests_closest_match() -> None:
    """Verify a misspelt type suggests the closest registered one."""
    registry = {"image_features": object, "features_embeddings": object}
    with pytest.raises(ValueError, match=r"did you mean 'features_embeddings'\?"):
        _init_components_from_list([{"name": "embed", "type": "feature_embedding"}], registry, "processor")


def test_unknown_type_without_close_match() -> None:
    """Verify an unrelated type fails without a misleading suggestion."""
    registry = {"image_features": object, "features_embeddings": object}
    with pytest.raises(ValueError, match=r"invalid type 'zzz'") as excinfo:
        _init_components_from_list([{"name": "x", "type": "zzz"}], registry, "processor")

    assert "did you mean" not in str(excinfo.value)
