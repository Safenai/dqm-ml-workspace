"""Unit tests for read/write-free import direction."""

from pathlib import Path

SATELLITE_MODULES = [
    "packages/dqm-ml-pytorch/src/dqm_ml_pytorch/image_embedding.py",
    "packages/dqm-ml-pytorch/src/dqm_ml_pytorch/text_embedding.py",
    "packages/dqm-ml-images/src/dqm_ml_images/visual_features.py",
    "packages/dqm-ml-encoders/src/dqm_ml_encoders/features/pca.py",
    "packages/dqm-ml-encoders/src/dqm_ml_encoders/features/text_tokens.py",
    "packages/dqm-ml-encoders/src/dqm_ml_encoders/features/text_hashing.py",
    "packages/dqm-ml-encoders/src/dqm_ml_encoders/tokenizer_file.py",
    "packages/dqm-ml-encoders/src/dqm_ml_encoders/features/tsne.py",
    "packages/dqm-ml-encoders/src/dqm_ml_encoders/inputs.py",
]

FORBIDDEN_IMPORTS = [
    "get_s3_filesystem",
    "ImageLoadingMixin",
    "s3fs",
    "fsspec",
    "pyarrow.parquet",
]


def test_image_processors_do_not_import_storage_helpers() -> None:
    """Satellite processors must not import storage or filesystem helpers."""
    root = Path(__file__).resolve().parents[2]
    for relative_path in SATELLITE_MODULES:
        source = (root / relative_path).read_text()
        for forbidden in FORBIDDEN_IMPORTS:
            assert forbidden not in source, f"{relative_path} references {forbidden}"
