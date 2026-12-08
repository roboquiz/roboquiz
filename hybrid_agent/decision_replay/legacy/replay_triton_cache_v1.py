"""Triton file cache with atomic writes inside each cache-key directory."""

import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from triton.runtime.cache import FileCacheManager


class SameDirectoryCacheManager(FileCacheManager):
    def put(self, data, filename, binary=True):
        if not self.cache_dir or self.lock_path is None:
            raise RuntimeError("No writable Triton cache directory")
        target = Path(self._make_path(filename))
        binary = isinstance(data, bytes)
        tmp = None
        try:
            with NamedTemporaryFile(
                mode="wb" if binary else "w", dir=target.parent, prefix=f".{target.name}.", delete=False
            ) as stream:
                tmp = Path(stream.name)
                stream.write(data if binary else str(data))
            os.replace(tmp, target)
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)
        return str(target)
