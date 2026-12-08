"""Select and validate the shared, OS-matched non-NVIDIA graphics libraries."""
import hashlib
import json
import os
from pathlib import Path
import platform
import sys

BASE = Path('./upstream_sources')
NAMES = {'ubuntu22.04': 'robodojo-graphics-ubuntu2204-v2',
         'ubuntu24.04': 'robodojo-graphics-ubuntu2404-v1'}
REQUIRED = ('libGL.so.1', 'libGLX.so.0', 'libGLdispatch.so.0',
            'libglib-2.0.so.0', 'libgthread-2.0.so.0')


def select_bundle(release, machine, override=None):
    os_id = release.get('ID', '') + release.get('VERSION_ID', '')
    if machine != 'x86_64' or os_id not in NAMES:
        raise RuntimeError(f'Unsupported host for vetted graphics runtime: os={os_id!r} arch={machine!r}; '
                           'provide a validated runtime for this OS/architecture')
    root = Path(override) if override else BASE / NAMES[os_id]
    manifest = json.loads((root / 'manifest.json').read_text())
    if manifest.get('os') != os_id or manifest.get('architecture') != machine or \
       manifest.get('ready') is not True or manifest.get('includes_nvidia_driver') is not False:
        raise RuntimeError(f'Unsafe or OS-mismatched graphics manifest: {root}')
    entries = {item['name']: item for item in manifest.get('libraries', [])}
    for name in REQUIRED:
        path = root / 'lib' / name
        item = entries.get(name)
        if item is None or not path.is_file():
            raise FileNotFoundError(f'Graphics runtime missing {name}: {root}')
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(chunk)
        if digest.hexdigest() != item.get('sha256'):
            raise RuntimeError(f'Graphics runtime checksum mismatch: {path}')
    return root


def main():
    root = select_bundle(platform.freedesktop_os_release(), platform.machine(),
                         os.environ.get('OPENWAM_GRAPHICS_ROOT'))
    print(f'[GRAPHICS] validated runtime: {root}', file=sys.stderr, flush=True)
    print(root)


if __name__ == '__main__':
    main()
