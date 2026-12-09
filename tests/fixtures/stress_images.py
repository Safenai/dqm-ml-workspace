"""Image generators for visual features stress tests.

Each function returns either a single JPEG ``bytes`` object or a ``list[bytes]``
of related variants.  Callers compose the generators they need.
"""

import io

import numpy as np
from PIL import Image, ImageDraw

from tests.utils.seeds import get_test_seed


def _jpg_bytes(img: Image.Image, quality: int = 95) -> bytes:
    """Encode a PIL Image as JPEG bytes.

    Args:
        img: PIL Image to encode.
        quality: JPEG quality setting 1-100 (default: 95).

    Returns:
        JPEG-encoded bytes of the image.
    """
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    return buf.getvalue()


def _uniform_image(r: int, g: int, b: int, w: int = 100, h: int = 70) -> bytes:
    """Create a uniform color image as JPEG bytes.

    Args:
        r: Red channel value 0-255.
        g: Green channel value 0-255.
        b: Blue channel value 0-255.
        w: Image width (default: 100).
        h: Image height (default: 70).

    Returns:
        JPEG-encoded bytes of the uniform image.
    """
    return _jpg_bytes(Image.new("RGB", (w, h), (r, g, b)))


def uniform_black() -> bytes:
    """Return a pure black (0, 0, 0) JPEG image."""
    return _uniform_image(0, 0, 0)


def uniform_white() -> bytes:
    """Return a pure white (255, 255, 255) JPEG image."""
    return _uniform_image(255, 255, 255)


def uniform_gray() -> bytes:
    """Return a mid-gray (128, 128, 128) JPEG image."""
    return _uniform_image(128, 128, 128)


def uniform_series() -> list[bytes]:
    """Return a series of uniform images: black, white, gray."""
    return [uniform_black(), uniform_white(), uniform_gray()]


def checkerboard(w: int = 100, h: int = 70, step: int = 4) -> bytes:
    """Return a checkerboard pattern JPEG image.

    Args:
        w: Image width (default: 100).
        h: Image height (default: 70).
        step: Size of each checkerboard square (default: 4).

    Returns:
        JPEG-encoded bytes of the checkerboard image.
    """
    cb = Image.new("L", (w, h), 0)
    pix = cb.load()
    for x in range(w):
        for y in range(h):
            if (x // step + y // step) % 2 == 0:
                pix[x, y] = 255
    return _jpg_bytes(cb.convert("RGB"))


def gaussian_noise_images(rng: np.random.Generator, n: int = 2, w: int = 100, h: int = 70) -> list[bytes]:
    """Return n JPEG images filled with Gaussian noise.

    Args:
        rng: NumPy random generator.
        n: Number of images to generate (default: 2).
        w: Image width (default: 100).
        h: Image height (default: 70).

    Returns:
        List of JPEG-encoded bytes.
    """
    return [_jpg_bytes(Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8), mode="RGB")) for _ in range(n)]


def salt_pepper_images(rng: np.random.Generator, n: int = 2, w: int = 100, h: int = 70) -> list[bytes]:
    """Return n JPEG images with salt-and-pepper noise.

    Args:
        rng: NumPy random generator.
        n: Number of images to generate (default: 2).
        w: Image width (default: 100).
        h: Image height (default: 70).

    Returns:
        List of JPEG-encoded bytes.
    """
    images: list[bytes] = []
    size = w * h
    for _ in range(n):
        base = np.full((h, w, 3), 128, dtype=np.uint8)
        n_salt = rng.choice(size, size=500, replace=False)
        n_pepper = rng.choice(size, size=500, replace=False)
        base.reshape(-1, 3)[n_salt] = [255, 255, 255]
        base.reshape(-1, 3)[n_pepper] = [0, 0, 0]
        images.append(_jpg_bytes(Image.fromarray(base, mode="RGB")))
    return images


def near_uniform_images(
    rng: np.random.Generator, base_values: tuple[int, ...] = (64, 192), w: int = 100, h: int = 70
) -> list[bytes]:
    """Return near-uniform images with small random noise.

    Args:
        rng: NumPy random generator.
        base_values: Tuple of base RGB values for each image (default: (64, 192)).
        w: Image width (default: 100).
        h: Image height (default: 70).

    Returns:
        List of JPEG-encoded bytes, one per base value.
    """
    images: list[bytes] = []
    for base_val in base_values:
        arr = np.full((h, w, 3), base_val, dtype=np.uint8)
        noise = rng.integers(-1, 2, (h, w, 3), dtype=np.int8)
        arr = np.clip(arr.astype(np.int16) + noise.astype(np.int16), 0, 255).astype(np.uint8)
        images.append(_jpg_bytes(Image.fromarray(arr, mode="RGB")))
    return images


def jpeg_artifact_images(
    colors: list[tuple[int, int, int]], quality: int = 5, w: int = 100, h: int = 70
) -> list[bytes]:
    """Return JPEG images with visible compression artifacts.

    Args:
        colors: List of (R, G, B) tuples for base colors.
        quality: JPEG quality 1-100 (default: 5, very low for artifacts).
        w: Image width (default: 100).
        h: Image height (default: 70).

    Returns:
        List of JPEG-encoded bytes.
    """
    images: list[bytes] = []
    for color in colors:
        img = Image.new("RGB", (w, h), color)
        draw = ImageDraw.Draw(img)
        draw.rectangle([10, 10, w - 10, h - 10], fill=(255 - color[0], 255 - color[1], 255 - color[2]))
        images.append(_jpg_bytes(img, quality=quality))
    return images


def thin_image_tall(w: int = 1, h: int = 500) -> bytes:
    """Return a tall, thin gray JPEG image.

    Args:
        w: Image width (default: 1).
        h: Image height (default: 500).

    Returns:
        JPEG-encoded bytes.
    """
    return _jpg_bytes(Image.new("RGB", (w, h), (128, 128, 128)))


def thin_image_wide(w: int = 500, h: int = 1) -> bytes:
    """Return a wide, thin gray JPEG image.

    Args:
        w: Image width (default: 500).
        h: Image height (default: 1).

    Returns:
        JPEG-encoded bytes.
    """
    return _jpg_bytes(Image.new("RGB", (w, h), (128, 128, 128)))


def tiny_2x2_image() -> bytes:
    """Return a tiny 2x2 green JPEG image."""
    return _jpg_bytes(Image.new("RGB", (2, 2), (0, 255, 0)))


def single_pixel_contrast_image(w: int = 100, h: int = 70) -> bytes:
    """Return an image with a single contrasting pixel in the center.

    Args:
        w: Image width (default: 100).
        h: Image height (default: 70).

    Returns:
        JPEG-encoded bytes.
    """
    img = Image.new("RGB", (w, h), (100, 100, 100))
    img.putpixel((w // 2, h // 2), (255, 0, 0))
    return _jpg_bytes(img)


def gradient_images(vertical: bool = True, w: int = 100, h: int = 70) -> list[bytes]:
    """Return a gradient image (vertical or horizontal).

    Args:
        vertical: If True, vertical gradient; else horizontal (default: True).
        w: Image width (default: 100).
        h: Image height (default: 70).

    Returns:
        List containing one JPEG-encoded bytes.
    """
    grad = Image.new("L", (w, h), 0)
    for x in range(w):
        for y in range(h):
            if vertical:
                grad.putpixel((x, y), int(255 * y / (h - 1)))
            else:
                grad.putpixel((x, y), int(255 * x / (w - 1)))
    return [_jpg_bytes(grad.convert("RGB"))]


def random_rgb_noise_images(rng: np.random.Generator, n: int = 2, w: int = 100, h: int = 70) -> list[bytes]:
    """Return n images with independent random RGB channels.

    Args:
        rng: NumPy random generator.
        n: Number of images to generate (default: 2).
        w: Image width (default: 100).
        h: Image height (default: 70).

    Returns:
        List of JPEG-encoded bytes.
    """
    images: list[bytes] = []
    for _ in range(n):
        r_ch = rng.integers(0, 256, (h, w), dtype=np.uint8)
        g_ch = rng.integers(0, 256, (h, w), dtype=np.uint8)
        b_ch = rng.integers(0, 256, (h, w), dtype=np.uint8)
        rgb = np.stack([r_ch, g_ch, b_ch], axis=-1)
        images.append(_jpg_bytes(Image.fromarray(rgb, mode="RGB")))
    return images


def generate_stress_images() -> list[bytes]:
    """Generate 20 stress-test images covering edge cases for visual features.

    Composes the individual generators above with a shared RNG seed.
    """
    rng = np.random.default_rng(get_test_seed())
    return [
        *uniform_series(),
        checkerboard(),
        *gaussian_noise_images(rng, 2),
        *salt_pepper_images(rng, 2),
        *near_uniform_images(rng),
        *jpeg_artifact_images([(0, 0, 0), (255, 0, 0)], quality=5),
        thin_image_tall(),
        thin_image_wide(),
        tiny_2x2_image(),
        single_pixel_contrast_image(),
        *gradient_images(vertical=True),
        *gradient_images(vertical=False),
        *random_rgb_noise_images(rng, 2),
    ]
