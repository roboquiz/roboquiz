"""Use same-directory atomic publication for Triton in an AIHC write scope."""

import os
import tempfile

from triton.runtime.cache import FileCacheManager


class SameDirectoryCache(FileCacheManager):
    def put(self, data, filename, binary=True):
        if not self.cache_dir:
            raise RuntimeError("Missing Triton cache directory")
        target = self._make_path(filename)
        temporary = None
        try:
            binary = isinstance(data, bytes)
            mode = "wb" if binary else "w"
            options = {} if binary else {"encoding": "utf-8"}
            with tempfile.NamedTemporaryFile(
                mode=mode, dir=self.cache_dir, prefix=".triton-", delete=False, **options
            ) as stream:
                temporary = stream.name
                stream.write(data if binary else str(data))
            os.replace(temporary, target)
        finally:
            if temporary is not None and os.path.exists(temporary):
                os.unlink(temporary)
        return target
