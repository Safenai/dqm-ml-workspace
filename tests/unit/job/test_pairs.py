"""Unit tests of ``resolve_pairs``: which selection pairs the gap processors compare."""

import logging

from dqm_ml_core.models.dataloaders import PairsConfig
from dqm_ml_job.pairs import resolve_pairs
import pytest

NAMES = ["coco_train", "coco_val", "coco_extra", "kitti", "cam1", "cam2", "cam3"]


def _pairs(include: list[list[str]] | None = None, exclude: list[list[str]] | None = None) -> PairsConfig:
    return PairsConfig(include=include, exclude=exclude)


def test_no_config_gives_all_combinations_in_discovery_order() -> None:
    """Without pairs, every combination is compared, the first discovered selection as source."""
    assert resolve_pairs(None, ["a", "b", "c"]) == [("a", "b"), ("a", "c"), ("b", "c")]
    assert resolve_pairs(_pairs(), ["a", "b", "c"]) == [("a", "b"), ("a", "c"), ("b", "c")]


def test_no_config_with_one_selection_gives_nothing() -> None:
    """One selection and no pairs block: nothing to compare, no error."""
    assert resolve_pairs(None, ["a"]) == []


def test_exact_pair() -> None:
    """An exact pair keeps only that comparison."""
    assert resolve_pairs(_pairs([["coco_val", "kitti"]]), NAMES) == [("coco_val", "kitti")]


def test_reversed_and_duplicate_pairs_give_one_pair() -> None:
    """Order does not matter and a pair written twice is compared once, in discovery order."""
    pairs = _pairs([["kitti", "coco_val"], ["coco_val", "kitti"]])
    assert resolve_pairs(pairs, NAMES) == [("coco_val", "kitti")]


def test_one_pattern_alone_gives_pairs_among_its_matches() -> None:
    """A single pattern compares its matches with each other, loader names included."""
    assert resolve_pairs(_pairs([["coco_*"]]), NAMES) == [
        ("coco_train", "coco_val"),
        ("coco_train", "coco_extra"),
        ("coco_val", "coco_extra"),
    ]


def test_pattern_and_name_give_the_product() -> None:
    """Two elements compare every match of the first with every match of the second."""
    assert resolve_pairs(_pairs([["coco_*", "kitti"]]), NAMES) == [
        ("coco_train", "kitti"),
        ("coco_val", "kitti"),
        ("coco_extra", "kitti"),
    ]


@pytest.mark.parametrize("pattern", ["cam?", "cam[12]"])
def test_question_mark_and_brackets(pattern: str) -> None:
    """``?`` and ``[...]`` match like shell wildcards."""
    expected = {"cam?": [("cam1", "cam2"), ("cam1", "cam3"), ("cam2", "cam3")], "cam[12]": [("cam1", "cam2")]}
    assert resolve_pairs(_pairs([[pattern]]), NAMES) == expected[pattern]


def test_self_pairs_are_dropped() -> None:
    """A selection matched on both sides is never compared with itself."""
    assert resolve_pairs(_pairs([["cam[12]", "cam*"]]), NAMES) == [
        ("cam1", "cam2"),
        ("cam1", "cam3"),
        ("cam2", "cam3"),
    ]


def test_exclude_applies_after_include() -> None:
    """``exclude`` removes pairs from ``include``, or from every pair when ``include`` is omitted."""
    assert resolve_pairs(_pairs([["coco_*"]], [["coco_train", "coco_extra"]]), NAMES) == [
        ("coco_train", "coco_val"),
        ("coco_val", "coco_extra"),
    ]
    assert resolve_pairs(_pairs(exclude=[["a", "c"]]), ["a", "b", "c"]) == [("a", "b"), ("b", "c")]


@pytest.mark.parametrize(
    "pairs",
    [_pairs([["coco_val", "kiti"]]), _pairs([["coco_*"]], [["coco_val", "kiti"]])],
    ids=["include", "exclude"],
)
def test_unmatched_exact_name_is_an_error_listing_the_names(pairs: PairsConfig) -> None:
    """A name that is not a selection stops the job and lists the selection names, sorted."""
    with pytest.raises(ValueError, match=r"'kiti' is not a selection; selections are \['cam1', 'cam2'"):
        resolve_pairs(pairs, NAMES)


def test_unmatched_wildcard_warns(caplog: pytest.LogCaptureFixture) -> None:
    """A pattern matching nothing is a warning, not an error."""
    with caplog.at_level(logging.WARNING):
        result = resolve_pairs(_pairs([["coco_*"], ["nus*", "kitti"]]), NAMES)
    assert result[0] == ("coco_train", "coco_val")
    assert "pattern 'nus*' matches no selection" in caplog.text


def test_nothing_left_is_an_error() -> None:
    """Pairs that leave no comparison stop the job."""
    pairs = _pairs([["coco_val", "kitti"]], [["kitti", "coco_*"]])
    with pytest.raises(ValueError, match="no comparison is left"):
        resolve_pairs(pairs, NAMES)
