"""Download a class-filtered subset of COCO-2017 from the official COCO servers.

The annotations archive and the images come from ``images.cocodataset.org``,
which serves them over plain HTTP only. Files are kept in a cache directory
(``~/.cache/dqm-ml/coco-2017`` by default, or ``DQM_ML_COCO_DIR``) and reused
by later runs.
"""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
from typing import Any
import urllib.request
import zipfile

ANNOTATIONS_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
_TRAIN_ANNOTATIONS = "annotations/instances_train2017.json"
_DOWNLOAD_ATTEMPTS = 3
_DOWNLOAD_TIMEOUT_S = 60
_DOWNLOAD_THREADS = 16


def coco_cache_dir() -> Path:
    """Return the COCO cache directory, from ``DQM_ML_COCO_DIR`` or the user cache."""
    configured = os.environ.get("DQM_ML_COCO_DIR")
    if configured:
        return Path(configured)
    return Path.home() / ".cache" / "dqm-ml" / "coco-2017"


def _download(url: str, dest: Path) -> None:
    """Download ``url`` to ``dest`` through a temporary file, retrying on network errors."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name(dest.name + ".part")
    last_error: OSError | None = None
    for _ in range(_DOWNLOAD_ATTEMPTS):
        try:
            with urllib.request.urlopen(url, timeout=_DOWNLOAD_TIMEOUT_S) as response, partial.open("wb") as out:  # noqa: S310
                shutil.copyfileobj(response, out)
            partial.replace(dest)
            return
        except OSError as error:
            last_error = error
    raise RuntimeError(f"Could not download {url} after {_DOWNLOAD_ATTEMPTS} attempts") from last_error


def load_train_annotations(cache_dir: Path) -> dict[str, Any]:
    """Return the COCO-2017 train annotations, downloading and extracting them on first use."""
    annotations_path = cache_dir / "instances_train2017.json"
    if not annotations_path.exists():
        archive = cache_dir / "annotations_trainval2017.zip"
        if not archive.exists():
            _download(ANNOTATIONS_URL, archive)
        with zipfile.ZipFile(archive) as zf, zf.open(_TRAIN_ANNOTATIONS) as src, annotations_path.open("wb") as out:
            shutil.copyfileobj(src, out)
        archive.unlink()
    with annotations_path.open() as f:
        annotations: dict[str, Any] = json.load(f)
    return annotations


def select_images(annotations: dict[str, Any], classes: list[str], max_images: int) -> list[dict[str, Any]]:
    """Return the first ``max_images`` images, by id, that show at least one of ``classes``."""
    wanted = {cat["id"] for cat in annotations["categories"] if cat["name"] in classes}
    image_ids = {ann["image_id"] for ann in annotations["annotations"] if ann["category_id"] in wanted}
    images = sorted((img for img in annotations["images"] if img["id"] in image_ids), key=lambda img: img["id"])
    return images[:max_images]


def download_images(images: list[dict[str, Any]], image_dir: Path) -> list[Path]:
    """Download the images missing from ``image_dir`` and return all their paths, sorted by name."""
    image_dir.mkdir(parents=True, exist_ok=True)
    missing = [img for img in images if not (image_dir / img["file_name"]).exists()]
    with ThreadPoolExecutor(max_workers=_DOWNLOAD_THREADS) as pool:
        list(pool.map(lambda img: _download(img["coco_url"], image_dir / img["file_name"]), missing))
    return sorted(image_dir / img["file_name"] for img in images)


def first_class_by_image(annotations: dict[str, Any]) -> dict[int, str]:
    """Map each image id to the class name of its first annotation."""
    categories = {cat["id"]: cat["name"] for cat in annotations["categories"]}
    image_to_class: dict[int, str] = {}
    for ann in annotations["annotations"]:
        image_to_class.setdefault(ann["image_id"], categories[ann["category_id"]])
    return image_to_class
