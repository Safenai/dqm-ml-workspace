"""Image failures follow the ``errors.images`` policies, the same way in both image processors.

An image whose format is not recognized follows ``on_unsupported_format``;
an image that cannot be decoded (truncated, corrupt) follows
``on_decode_failure``; a failure after decoding follows
``on_transform_error``. ``fail_fast`` raises, ``silent_fail`` gives a null
feature and counts the failure.
"""

from collections.abc import Callable
import io
from typing import Any

from dqm_ml_core.models.global_ import ErrorsConfig, ImageErrorsConfig
from dqm_ml_images import VisualFeaturesProcessor
from dqm_ml_pytorch import ImageEmbeddingProcessor
import numpy as np
from PIL import Image, UnidentifiedImageError
import pytest

POLICIES = ("on_unsupported_format", "on_decode_failure", "on_transform_error")


def _jpeg() -> bytes:
    buffer = io.BytesIO()
    pixels = np.random.default_rng(0).integers(0, 256, (32, 32, 3), dtype=np.uint8)
    Image.fromarray(pixels, "RGB").save(buffer, format="JPEG")
    return buffer.getvalue()


def _fail(*_: Any) -> None:
    raise ValueError("transform failed")


def _visual() -> tuple[Any, Callable[[Any], Any]]:
    proc = VisualFeaturesProcessor(name="visual", config={"name": "visual", "columns": {"input": ["img"]}})
    return proc, lambda value: proc._process_single_image(0, value)


def _embedding() -> tuple[Any, Callable[[Any], Any]]:
    proc = ImageEmbeddingProcessor(name="embedding", config={"name": "embedding", "columns": {"input": ["img"]}})
    return proc, lambda value: proc._load_image_tensors([value])[0]


PROCESSORS = {"image_features": _visual, "features_embeddings": _embedding}


def _break_transform(proc: Any) -> None:
    if isinstance(proc, VisualFeaturesProcessor):
        proc._to_gray = _fail  # type: ignore[method-assign]
    else:
        proc.transform = _fail


CASES: dict[str, tuple[Callable[[], bytes], bool, type[Exception]]] = {
    "on_unsupported_format": (lambda: b"this is not an image", False, UnidentifiedImageError),
    "on_decode_failure": (lambda: _jpeg()[: len(_jpeg()) // 2], False, OSError),
    "on_transform_error": (_jpeg, True, ValueError),
}
"""Policy → (input value, whether the transform is broken, the error raised under ``fail_fast``)."""


def _errors(policy: str, action: str) -> ErrorsConfig:
    """``action`` for ``policy``, the opposite for the two others."""
    other = "silent_fail" if action == "fail_fast" else "fail_fast"
    values = {name: action if name == policy else other for name in POLICIES}
    return ErrorsConfig(max_failure_rate=1.0, images=ImageErrorsConfig(**values))


@pytest.mark.parametrize("processor", sorted(PROCESSORS))
@pytest.mark.parametrize("policy", POLICIES)
def test_fail_fast_raises(processor: str, policy: str) -> None:
    """The failure follows its own policy: ``fail_fast`` raises even when the other two are silent."""
    proc, process = PROCESSORS[processor]()
    make_value, broken_transform, error = CASES[policy]
    proc.errors_config = _errors(policy, "fail_fast")
    if broken_transform:
        _break_transform(proc)

    value = make_value()
    with pytest.raises(error):
        process(value)


@pytest.mark.parametrize("processor", sorted(PROCESSORS))
@pytest.mark.parametrize("policy", POLICIES)
def test_silent_fail_gives_none(processor: str, policy: str) -> None:
    """``silent_fail`` on the failure's own policy gives None and counts one failure."""
    proc, process = PROCESSORS[processor]()
    make_value, broken_transform, _ = CASES[policy]
    proc.errors_config = _errors(policy, "silent_fail")
    if broken_transform:
        _break_transform(proc)

    assert process(make_value()) is None
    assert (proc._failure_count, proc._total_count) == (1, 1)


@pytest.mark.parametrize("processor", sorted(PROCESSORS))
def test_null_from_the_loader_is_not_counted(processor: str) -> None:
    """A null image (already handled by the loader) is neither a failure nor a processed sample."""
    proc, process = PROCESSORS[processor]()
    proc.errors_config = ErrorsConfig(max_failure_rate=0.0)

    assert process(None) is None
    assert (proc._failure_count, proc._total_count) == (0, 0)


@pytest.mark.parametrize("processor", sorted(PROCESSORS))
def test_valid_image_counts_as_processed(processor: str) -> None:
    """A valid image is processed and counted."""
    proc, process = PROCESSORS[processor]()

    assert process(_jpeg()) is not None
    assert (proc._failure_count, proc._total_count) == (0, 1)
