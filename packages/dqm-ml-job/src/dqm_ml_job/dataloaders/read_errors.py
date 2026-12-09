"""How loaders handle read failures, following the job's ``errors`` policies.

A missing file (data file or image file) follows
``errors.tabular.on_file_not_found``; any other image read failure
(storage error, permission) follows ``errors.images.on_decode_failure``.
``fail_fast`` raises an error naming the loader and the path;
``silent_fail`` logs a warning and goes on.
"""

import logging
from typing import Any

from dqm_ml_core.models.global_ import ErrorsConfig

logger = logging.getLogger(__name__)


def loader_errors(config: dict[str, Any]) -> ErrorsConfig:
    """The ``errors`` policies a loader received from the job (built-in defaults otherwise)."""
    errors = config.get("errors")
    return ErrorsConfig.model_validate(errors) if errors else ErrorsConfig()


def on_missing_data_file(errors: ErrorsConfig, loader: str, path: str, exc: Exception) -> None:
    """Raise, or warn that the loader is skipped, for a data file that does not exist.

    Raises:
        FileNotFoundError: With ``on_file_not_found: fail_fast``.
    """
    if errors.policy("tabular", "on_file_not_found") == "fail_fast":
        raise FileNotFoundError(f"[{loader}] data file not found: {path}") from exc
    logger.warning("[%s] data file not found, loader skipped: %s", loader, path)


def on_image_read_failure(errors: ErrorsConfig, label: str, path: str, exc: Exception) -> None:
    """Raise, or warn that the image is null, for an image that cannot be read.

    Raises:
        FileNotFoundError: Missing file with ``on_file_not_found: fail_fast``.
        OSError: Other read failure with ``on_decode_failure: fail_fast``.
    """
    if isinstance(exc, FileNotFoundError):
        if errors.policy("tabular", "on_file_not_found") == "fail_fast":
            raise FileNotFoundError(f"[{label}] image file not found: {path}") from exc
    elif errors.policy("images", "on_decode_failure") == "fail_fast":
        raise OSError(f"[{label}] cannot read image {path}: {exc}") from exc
    logger.warning("[%s] failed to read image %s: %s", label, path, exc)
