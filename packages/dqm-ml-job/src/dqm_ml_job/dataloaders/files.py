"""File access for a loader: through its storage filesystem, or local files.

A loader with an S3 ``storage`` reads its data file and the images it lists
through that filesystem (the bucket prepended to relative paths); a loader
without one reads local files.
"""

from pathlib import Path
from typing import IO, Any

from dqm_ml_core.models.global_ import StorageConfig
import pyarrow.fs as pafs

from dqm_ml_job.utils.s3 import get_s3_filesystem, resolve_bucket_path


class LoaderFiles:
    """Open, test and read the files of one loader.

    Attributes:
        storage_config: The loader's validated storage block, if any.
        filesystem: The PyArrow filesystem for an S3 storage, None for local files.
    """

    def __init__(self, storage: dict[str, Any] | None):
        """Build the file access of a loader.

        Args:
            storage: The loader's ``storage`` block (already resolved against
                ``dataloaders.storage``, then the root ``storage``), or None
                for local files.
        """
        self.storage_config = StorageConfig.model_validate(storage) if storage else None
        self.filesystem: Any = None
        if self.storage_config is not None and self.storage_config.type == "s3":
            self.filesystem = get_s3_filesystem(self.storage_config)

    def _resolve(self, path: str) -> str:
        return resolve_bucket_path(self.filesystem, path, self.storage_config)

    def exists(self, path: str) -> bool:
        """Whether ``path`` is an existing file."""
        if self.filesystem is None:
            return Path(path).is_file()
        return bool(self.filesystem.get_file_info(self._resolve(path)).type == pafs.FileType.File)

    def open(self, path: str) -> IO[bytes]:
        """Open ``path`` for binary reading; the caller closes it."""
        if self.filesystem is None:
            return Path(path).open("rb")
        return self.filesystem.open_input_file(self._resolve(path))  # type: ignore[no-any-return]

    def read_bytes(self, path: str) -> bytes:
        """Read the whole file at ``path``."""
        with self.open(path) as handle:
            return bytes(handle.read())
