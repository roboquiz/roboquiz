"""Process-local repair for frozen native XPolicyLab package layouts.

Only the missing transport package is supplied by the evaluator runtime. Native
XPolicyLab modules retain priority; env/src/task search paths never change.
"""
from importlib import import_module, util
from importlib.machinery import PathFinder
from pathlib import Path
import sys

from ..id24.runtime import ID24RuntimeError
from ..storage import file_sha


# Actual import closure of the existing evaluator's WsModelClient, excluding
# unused servers/policies. Pinning this closure prevents an unreviewed fallback.
TRANSPORT_SOURCES = {
    "__init__.py": "2c54dcd7b42943693289632dc3db9d33c7da645cbd8897d2ad86ea2426f6306a",
    "ws/__init__.py": "c844e87c471d4f8014e18d687194c29908707cc55a7ee3107ac7f3e93615129e",
    "ws/model_client.py": "cc98fe1fc9ad8e685d020eb6bb201766e1bb5198a3a87b731a2b942cadf113a4",
    "ws/protocol/__init__.py": "c24458b39a4b62defe9fc2d3b81dacc6cca2cb0456b5cca54bcd50bfbbf7407a",
    "ws/protocol/client.py": "41a61a4c5a28b1fd3091b845a5e0eb52f9edee715731fb1f521720953b92ad68",
    "ws/protocol/codec.py": "7b53fd6cef95f2cd57176b529a50197883d397e67fd6ee987e72c3444534b1fe",
    "ws/protocol/exceptions.py": "73161f4cdcc7ffc8a87cec94f5459bfcb9113076be272d6cb2a3ff8d69e0c6ce",
    "ws/protocol/keepalive.py": "7f6b9e636eefcd6c80a4b62e404a6f89e2f7e1a3b6008500312a972d6990a21d",
    "ws/protocol/messages.py": "d05c8cbc20e0cbe1502551864907f25897035993f920748c9290c944c959eab7",
    "ws/protocol/schemas.py": "2ac3e27fe21d8a0b006931642f8b4e6df0eb796507f48dad43630e8c1ea33313",
}


def install_transport_package_bridge(native_root, runtime_root):
    """Bind the existing transport without constructing a client or policy."""
    native = Path(native_root).resolve(strict=True) / "XPolicyLab"
    runtime = Path(runtime_root).resolve(strict=True) / "XPolicyLab"
    package = import_module("XPolicyLab")
    origin = Path(package.__file__).resolve(strict=True)
    if origin not in {native / "__init__.py", runtime / "__init__.py"}:
        raise ID24RuntimeError("id24_transport_package_origin_unexpected")
    before = list(package.__path__)
    if any(Path(path).resolve() not in {native, runtime} for path in before):
        raise ID24RuntimeError("id24_transport_package_search_path_unexpected")
    utils_spec = util.find_spec("XPolicyLab.utils")
    existing = (PathFinder.find_spec("XPolicyLab.utils.client_server", utils_spec.submodule_search_locations)
                if utils_spec is not None and utils_spec.submodule_search_locations is not None else None)
    fallback = existing is None
    selected = runtime / "utils/client_server" if fallback else Path(existing.origin).parent.resolve()
    if not fallback and selected != runtime / "utils/client_server":
        if not selected.is_relative_to(native):
            raise ID24RuntimeError("id24_transport_existing_origin_unexpected")
        return dict(schema="agentbench.id24.transport-package-bridge.v1", fallback_applied=False,
                    package_origin=str(origin), package_initializer_sha256=file_sha(origin),
                    package_paths_before=before, package_paths_after=before,
                    transport_source="existing_native_package", model_clients_constructed=0)
    sources = []
    for relative, expected in TRANSPORT_SOURCES.items():
        path = selected / relative
        if path.resolve(strict=True) != path or file_sha(path) != expected:
            raise ID24RuntimeError("id24_transport_source_changed:" + relative)
        sources.append(dict(path=str(path), sha256=expected))
    if fallback:
        if str(runtime) not in package.__path__:
            package.__path__.append(str(runtime))
        utils = import_module("XPolicyLab.utils")
        allowed = {native / "utils", runtime / "utils"}
        if any(Path(path).resolve() not in allowed for path in utils.__path__):
            raise ID24RuntimeError("id24_transport_utils_search_path_unexpected")
        if str(runtime / "utils") not in utils.__path__:
            utils.__path__.append(str(runtime / "utils"))
    # The original eval import executes both spellings. Keep real dependency
    # errors visible, and verify neither name was supplied by another package.
    for name in ("client_server.ws.model_client", "XPolicyLab.utils.client_server.ws.model_client"):
        module = import_module(name)
        if Path(module.__file__).resolve(strict=True) != selected / "ws/model_client.py":
            raise ID24RuntimeError("id24_transport_model_client_origin_unexpected")
    loaded = []
    for name, module in tuple(sys.modules.items()):
        if name == "client_server" or name.startswith("client_server.") or name == "XPolicyLab.utils.client_server" or name.startswith("XPolicyLab.utils.client_server."):
            path = Path(module.__file__).resolve(strict=True)
            if not path.is_relative_to(selected) or path.relative_to(selected).as_posix() not in TRANSPORT_SOURCES:
                raise ID24RuntimeError("id24_transport_imported_source_unexpected:" + name)
            digest = file_sha(path)
            if digest != TRANSPORT_SOURCES[path.relative_to(selected).as_posix()]:
                raise ID24RuntimeError("id24_transport_imported_source_changed:" + name)
            loaded.append(dict(module=name, path=str(path), sha256=digest))
    return dict(schema="agentbench.id24.transport-package-bridge.v1", fallback_applied=fallback,
                package_origin=str(origin), package_initializer_sha256=file_sha(origin),
                package_paths_before=before, package_paths_after=list(package.__path__),
                source_files=sources, loaded_sources=loaded,
                transport_source="source_bound_evaluator_package", model_clients_constructed=0)
