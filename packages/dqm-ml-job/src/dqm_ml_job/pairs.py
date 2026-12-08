"""Resolution of ``dataloaders.pairs`` into the selection pairs the gap processors compare."""

import fnmatch
import itertools
import logging

from dqm_ml_core.models.dataloaders import PairsConfig
from dqm_ml_core.utils.matching import has_pattern

logger = logging.getLogger(__name__)


def _expand(element: str, names: list[str]) -> list[str]:
    """Return the selection names an element of a pair entry names.

    Args:
        element: A selection name, or a pattern with ``*``, ``?`` or ``[...]``.
        names: The selection names, in discovery order.

    Returns:
        The matching names, in discovery order.

    Raises:
        ValueError: If an exact name is not a selection.
    """
    if has_pattern(element):
        matches = fnmatch.filter(names, element)
        if not matches:
            logger.warning(f"pairs: pattern '{element}' matches no selection")
        return matches
    if element not in names:
        raise ValueError(f"pairs: '{element}' is not a selection; selections are {sorted(names)}")
    return [element]


def _entry_pairs(entry: list[str], names: list[str]) -> set[frozenset[str]]:
    """Return the unordered pairs one entry of ``include`` or ``exclude`` names.

    One element gives every pair among its matches; two elements give the
    product of their matches. A selection is never paired with itself.

    Args:
        entry: One or two selection names or patterns.
        names: The selection names, in discovery order.

    Returns:
        The set of unordered pairs.
    """
    if len(entry) == 1:
        matches = _expand(entry[0], names)
        return {frozenset(p) for p in itertools.combinations(matches, 2)}
    left, right = _expand(entry[0], names), _expand(entry[1], names)
    return {frozenset((a, b)) for a in left for b in right if a != b}


def resolve_pairs(pairs: PairsConfig | None, names: list[str]) -> list[tuple[str, str]]:
    """Resolve the configured pairs against the discovered selection names.

    Without ``include``, every pair of selections is compared. ``exclude`` is
    removed after ``include``. Each pair keeps the discovery order: the first
    discovered selection is the source.

    Args:
        pairs: The ``dataloaders.pairs`` block, or None.
        names: The selection names, in discovery order.

    Returns:
        The (source, target) pairs, in discovery order.

    Raises:
        ValueError: If an exact name is not a selection, or if pairs are
            configured and no comparison is left.
    """
    all_pairs = list(itertools.combinations(names, 2))
    if pairs is None:
        return all_pairs

    included = {frozenset(p) for p in all_pairs}
    if pairs.include is not None:
        included = set().union(*(_entry_pairs(entry, names) for entry in pairs.include))
    excluded: set[frozenset[str]] = set().union(*(_entry_pairs(entry, names) for entry in pairs.exclude or []))

    kept = [p for p in all_pairs if frozenset(p) in included - excluded]
    if not kept:
        raise ValueError(f"pairs: no comparison is left among the selections {sorted(names)}")
    return kept
