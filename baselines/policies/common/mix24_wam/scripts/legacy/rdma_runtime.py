"""Read-only validation of the external RDMA bundle and mlx5 device discovery."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import platform
import re


def validate_bundle(root):
    root = Path(root).resolve()
    m = json.loads((root/'manifest.json').read_text())
    if not m.get('ready') or m.get('kind') != 'rdma-userspace' or m.get('includes_kernel_or_nvidia_driver') is not False:
        raise ValueError(f'Invalid RDMA bundle: {root}')
    if platform.machine() != m['architecture']:
        raise ValueError('RDMA bundle architecture mismatch')
    libc, version = platform.libc_ver()
    if libc != 'glibc' or tuple(map(int, version.split('.'))) < tuple(map(int, m['minimum_glibc'].split('.'))):
        raise ValueError(f'RDMA bundle needs glibc >= {m["minimum_glibc"]}; got {libc} {version}')
    if not m.get('libraries'):
        raise ValueError('RDMA bundle has no libraries')
    for item in m['libraries']:
        if Path(item['name']).name != item['name']:
            raise ValueError('Invalid bundle filename')
        if hashlib.sha256((root/'lib'/item['name']).read_bytes()).hexdigest() != item['sha256']:
            raise ValueError(f'RDMA bundle missing or modified: {item["name"]}')
    names = {item['name'] for item in m['libraries']}
    if not {'libibverbs.so.1', 'libmlx5.so.1', m['provider']} <= names:
        raise ValueError('RDMA bundle incomplete')
    if not re.fullmatch(r'libmlx5-rdmav[0-9]+\.so', m['provider']):
        raise ValueError('Unexpected mlx5 provider name')
    return m


def check_libraries():
    root = os.environ.get('RDMA_RUNTIME_ROOT')
    if root:
        manifest = validate_bundle(root)
        print('[RDMA BUNDLE] '+json.dumps(dict(root=root, minimum_glibc=manifest['minimum_glibc'],
              provider=manifest['provider'], bytes=manifest['total_bytes'])), flush=True)
    handles = [ctypes.CDLL(name, use_errno=True) for name in ('libibverbs.so.1', 'libmlx5.so.1')]
    if root:
        handles.append(ctypes.CDLL(str(Path(root)/'lib'/manifest['provider']), use_errno=True))
    print('[RDMA LIBRARIES] libibverbs + libmlx5 loaded', flush=True)
    return handles


def device_names(handles, *, require_devices=True):
    lib = handles[0]
    lib.ibv_get_device_list.argtypes = [ctypes.POINTER(ctypes.c_int)]
    lib.ibv_get_device_list.restype = ctypes.POINTER(ctypes.c_void_p)
    lib.ibv_get_device_name.argtypes = [ctypes.c_void_p]
    lib.ibv_get_device_name.restype = ctypes.c_char_p
    lib.ibv_free_device_list.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    lib.ibv_free_device_list.restype = None
    n = ctypes.c_int()
    devices = lib.ibv_get_device_list(ctypes.byref(n))
    if not devices:
        raise RuntimeError(f'ibv_get_device_list failed errno={ctypes.get_errno()}')
    try:
        names = [lib.ibv_get_device_name(devices[i]).decode() for i in range(n.value)]
    finally:
        lib.ibv_free_device_list(devices)
    if require_devices and not names:
        raise RuntimeError('Libraries load but no verbs devices discovered. Check mlx5 provider ABI, '
                           'kernel/device mapping and uverbs permissions (not just sysfs visibility).')
    print('[RDMA VERBS DEVICES] '+json.dumps(names), flush=True)
    return names


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--validate-bundle', type=Path)
    p.add_argument('--devices', action='store_true')
    a = p.parse_args()
    if a.validate_bundle:
        validate_bundle(a.validate_bundle)
        print('[RDMA BUNDLE VALID]', flush=True)
    else:
        handles = check_libraries()
        if a.devices:
            device_names(handles)
