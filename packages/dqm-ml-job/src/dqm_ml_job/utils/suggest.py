"""Closest-name suggestions for configuration error messages."""

from collections.abc import Iterable
import difflib
from typing import Any


def suggest_closest(comp_type: Any, registry: Iterable[str]) -> str | None:
    """Return the candidate closest to ``comp_type``, or ``None``.

    Scores each candidate as the maximum of the full-string
    similarity and the best ``_``-token-pair similarity, so a renamed
    key sharing a whole token (``embedding``) outranks a key sharing
    only characters (``features_embeddings``).  Candidates scoring
    below 0.5 are considered unrelated and yield no suggestion.

    Args:
        comp_type: The unknown component type from the config.
        registry: The valid names (a registry dict or any iterable of names).

    Returns:
        The closest candidate, or ``None`` when nothing is close.
    """
    tokens = str(comp_type).split("_")

    def similarity(a: str, b: str) -> float:
        return difflib.SequenceMatcher(None, a, b).ratio()

    best_key: str | None = None
    best_score = 0.0
    for key in registry:
        key_tokens = key.split("_")
        token_score = max((similarity(tok, ktok) for tok in tokens for ktok in key_tokens), default=0.0)
        score = max(similarity(str(comp_type), key), token_score)
        if score > best_score:
            best_key, best_score = key, score
    return best_key if best_score >= 0.5 else None
