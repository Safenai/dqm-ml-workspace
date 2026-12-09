"""Shared split-value resolution for data loaders.

This module contains helpers to resolve the list of split values used by
data loaders, whether the values are explicitly configured, auto-discovered
from the data, or expanded from wildcard patterns.
"""

from __future__ import annotations

from collections.abc import Callable
import logging
from typing import Any

from dqm_ml_core.models.dataloaders import SplitConfig
from dqm_ml_core.utils.matching import has_pattern, resolve_include_exclude, resolve_patterns

logger = logging.getLogger(__name__)


def resolve_split_values(
    split: SplitConfig,
    path: str,
    read_values: Callable[[str], list[Any]],
) -> list[str]:
    """Resolve the list of split values from configuration and data.

    Uses the explicitly configured ``split.values`` when provided, otherwise
    auto-discovers the unique values of the split column. Wildcard patterns in
    the configured values are expanded against the available data, and
    ``split.exclude`` patterns are applied last.

    Args:
        split: The validated split configuration.
        path: Path to the data source, used for logging.
        read_values: Callable that returns the unique raw values of a column.

    Returns:
        The resolved list of split values as strings.
    """
    values = split.values
    if values is None:
        logger.info(f"Discovering unique values for split_by='{split.by}' in {path}")
        values = [str(v) for v in read_values(split.by) if v is not None]
    elif any(has_pattern(v) for v in values):
        logger.info(f"Expanding wildcard values for split_by='{split.by}' in {path}")
        available = [str(v) for v in read_values(split.by) if v is not None]
        values = resolve_patterns(values, available)

    if split.exclude:
        values = resolve_include_exclude(None, split.exclude, values)
    return values
