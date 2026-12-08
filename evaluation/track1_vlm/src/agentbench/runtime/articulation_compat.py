"""Read-only host copies for native articulation DOF metadata.

Isaac Sim SingleArticulation.dof_properties assembles a named NumPy array but
assigns some CUDA-backed view getters directly into it. Call the original SDK
property through a temporary metadata-only proxy that copies those reads to
host memory. The real physics view, controller, joint commands, initializer,
rewards and invalid-action monitoring remain untouched.
"""

from functools import wraps
from inspect import getattr_static

import numpy as np


VERSION = "agentbench.native-articulation-dof-host-copy.v1"
_READS = frozenset(
    (
        "get_dof_types",
        "get_dof_limits",
        "get_drive_types",
        "get_max_efforts",
        "get_joint_max_velocities",
        "get_gains",
    )
)
_FIELDS = (
    "type",
    "hasLimits",
    "lower",
    "upper",
    "driveMode",
    "maxVelocity",
    "maxEffort",
    "stiffness",
    "damping",
)


class ArticulationMetadataInvalid(RuntimeError):
    category = "native_articulation_metadata_invalid"


def _host_copy(value):
    if isinstance(value, tuple):
        return tuple(_host_copy(part) for part in value)
    if isinstance(value, list):
        return [_host_copy(part) for part in value]
    if callable(getattr(value, "detach", None)):
        return value.detach().cpu().numpy().copy()
    if callable(getattr(value, "numpy", None)):
        return np.array(value.numpy(), copy=True)
    if isinstance(value, np.ndarray):
        return value.copy()
    return value


class _MetadataView:
    __slots__ = ("_native",)

    def __init__(self, native):
        object.__setattr__(self, "_native", native)

    def __setattr__(self, name, value):
        raise ArticulationMetadataInvalid("SDK metadata adapter is read-only")

    def __getattr__(self, name):
        if name not in _READS:
            raise ArticulationMetadataInvalid(f"Unsupported SDK metadata read: {name}")
        getter = getattr(self._native, name)

        @wraps(getter)
        def read(*args, **kwargs):
            return _host_copy(getter(*args, **kwargs))

        return read


class _MetadataObject:
    __slots__ = ("num_dof", "_articulation_view")

    def __init__(self, obj):
        object.__setattr__(self, "num_dof", obj.num_dof)
        object.__setattr__(
            self, "_articulation_view", _MetadataView(obj._articulation_view)
        )

    def __setattr__(self, name, value):
        raise ArticulationMetadataInvalid("SDK metadata adapter is read-only")


def install_articulation_dof_host_copy(articulation_class, *, audit=None):
    """Override only the supplied native object's read-only metadata property.

    The temporary proxies never replace a live object's _articulation_view and
    expose no setters. The original SDK getter still supplies the schema and
    computes every property. A missing native physics handle is a hard failure,
    so SDK getters cannot silently fall back to authoring USD drive properties.
    """
    marker = "_agentbench_dof_host_copy_version"
    installed = getattr(articulation_class, marker, None)
    if installed is not None:
        if installed != VERSION:
            raise ArticulationMetadataInvalid(
                "Another articulation compatibility patch is active"
            )
        return dict(version=VERSION, process_local=True, already_installed=True)
    descriptor = getattr_static(articulation_class, "dof_properties", None)
    if (
        not isinstance(descriptor, property)
        or descriptor.fget is None
        or descriptor.fset is not None
        or descriptor.fdel is not None
    ):
        raise ArticulationMetadataInvalid(
            "Native SDK dof_properties is not a read-only property"
        )
    original_getter = descriptor.fget

    @wraps(original_getter)
    def dof_properties(obj):
        view = obj._articulation_view
        if not view.is_physics_handle_valid():
            raise ArticulationMetadataInvalid(
                "Native articulation physics handle is unavailable"
            )
        result = original_getter(_MetadataObject(obj))
        if (
            not isinstance(result, np.ndarray)
            or result.shape != (obj.num_dof,)
            or result.dtype.names != _FIELDS
        ):
            raise ArticulationMetadataInvalid("Native SDK DOF metadata schema changed")
        if audit is not None:
            audit(
                dict(
                    event="articulation_dof_metadata_host_copy",
                    version=VERSION,
                    prim_path=str(getattr(obj, "_prim_path", "")),
                    num_dof=int(obj.num_dof),
                    native_view_device=str(getattr(view, "_device", "")),
                    metadata_fields=list(result.dtype.names),
                    original_sdk_getter=f"{original_getter.__module__}.{original_getter.__qualname__}",
                    native_physics_handle_valid=True,
                    native_view_replaced=False,
                    joint_commands_changed=False,
                    policy_control_steps_added=0,
                )
            )
        return result

    articulation_class.dof_properties = property(dof_properties, doc=descriptor.__doc__)
    setattr(articulation_class, marker, VERSION)
    return dict(
        version=VERSION,
        process_local=True,
        already_installed=False,
        physics_preserved="native articulation",
        metadata_only=True,
        policy_control_steps_added=0,
    )
