"""CPU-only regressions for the native CUDA metadata boundary."""

from collections import Counter

import numpy as np
import pytest

from agentbench.runtime.articulation_compat import (
    ArticulationMetadataInvalid,
    VERSION,
    install_articulation_dof_host_copy,
)


FIELDS = (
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


class CudaTensor:
    """Refuse implicit NumPy conversion, as a real CUDA tensor does."""

    device = "cuda:0"

    def __init__(self, values, events):
        self.values = np.asarray(values)
        self.events = events

    def __array__(self, *args, **kwargs):
        raise TypeError("can't convert cuda:0 device type tensor to numpy")

    def __getitem__(self, key):
        return CudaTensor(self.values[key], self.events)

    def detach(self):
        self.events.append("detach")
        return self

    def cpu(self):
        self.events.append("cpu")
        return HostTensor(self.values, self.events)


class HostTensor:
    def __init__(self, values, events):
        self.values = values
        self.events = events

    def numpy(self):
        self.events.append("numpy")
        return self.values


class View:
    def __init__(self, *, cuda=True, valid=True, all_cuda=False):
        self.cuda = cuda
        self.valid = valid
        self.all_cuda = all_cuda
        self.calls = Counter()
        self.conversions = []
        self.values = dict(
            get_dof_types=[[1, 2]],
            get_dof_limits=[[[-0.5, 0.5], [0.0, 0.04]]],
            get_drive_types=[[1, 2]],
            get_max_efforts=[[20.0, 30.0]],
            get_joint_max_velocities=[[1.5, 2.5]],
            get_gains=([[6000.0, 1000.0]], [[3000.0, 100.0]]),
        )

    def is_physics_handle_valid(self):
        return self.valid

    def __getattr__(self, name):
        if name not in self.values:
            raise AttributeError(name)

        def read(*args, **kwargs):
            self.calls[name] += 1

            def convert(values):
                if self.cuda and (
                    self.all_cuda
                    or name
                    in {"get_max_efforts", "get_joint_max_velocities", "get_gains"}
                ):
                    return CudaTensor(values, self.conversions)
                return np.asarray(values)

            value = self.values[name]
            if name == "get_gains":
                return tuple(convert(part) for part in value)
            return convert(value)

        return read


def classes():
    class SDKArticulation:
        def __init__(self, view):
            self._articulation_view = view
            self.positions = object()
            self.steps = 0

        @property
        def num_dof(self):
            return 2

        @property
        def dof_properties(self):
            # The installed SDK's exact NumPy assignment pattern. Its original
            # getter must still compute every field after adaptation.
            dtype = np.dtype(
                [
                    ("type", int),
                    ("hasLimits", bool),
                    ("lower", float),
                    ("upper", float),
                    ("driveMode", int),
                    ("maxVelocity", float),
                    ("maxEffort", float),
                    ("stiffness", float),
                    ("damping", float),
                ]
            )
            properties = np.zeros(self.num_dof, dtype=dtype)
            properties["type"] = self._articulation_view.get_dof_types()[0]
            properties["lower"] = self._articulation_view.get_dof_limits()[0][:, 0]
            properties["upper"] = self._articulation_view.get_dof_limits()[0][:, 1]
            properties["hasLimits"] = properties["lower"] < properties["upper"]
            properties["driveMode"] = self._articulation_view.get_drive_types()[0]
            properties["maxEffort"] = self._articulation_view.get_max_efforts()[0]
            properties["maxVelocity"] = (
                self._articulation_view.get_joint_max_velocities()[0]
            )
            stiffnesses, dampings = self._articulation_view.get_gains()
            properties["stiffness"] = stiffnesses[0]
            properties["damping"] = dampings[0]
            return properties

        def initialize(self):
            self.upper_joint_positions = self.dof_properties["upper"].copy()
            self.lower_joint_positions = self.dof_properties["lower"].copy()
            self.initial_joint_positions = self.get_current_joint_positions()

        def get_current_joint_positions(self):
            return self.positions

        def set_current_joint_positions(self, positions):
            self.positions = positions

    class NativeArticulation(SDKArticulation):
        pass

    return SDKArticulation, NativeArticulation


def test_reproduces_real_cuda_numpy_failure_without_adapter():
    _, native = classes()
    with pytest.raises(TypeError, match="cuda:0"):
        native(View()).initialize()


@pytest.mark.parametrize("cuda,all_cuda", [(True, False), (True, True), (False, False)])
def test_original_getter_preserves_all_fields_and_live_view(cuda, all_cuda):
    sdk, native = classes()
    expected = sdk(View(cuda=False)).dof_properties
    original_getter = sdk.dof_properties
    original_initialize = native.initialize
    original_setter = native.set_current_joint_positions
    view = View(cuda=cuda, all_cuda=all_cuda)
    obj = native(view)
    positions = obj.positions
    events = []
    installed = install_articulation_dof_host_copy(native, audit=events.append)
    actual = obj.dof_properties
    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == expected.dtype
    assert actual.dtype.names == FIELDS
    assert obj._articulation_view is view
    assert sdk.dof_properties is original_getter
    assert native.initialize is original_initialize
    assert native.set_current_joint_positions is original_setter
    assert obj.positions is positions
    assert obj.steps == 0
    assert view.calls == Counter(
        get_dof_types=1,
        get_dof_limits=2,
        get_drive_types=1,
        get_max_efforts=1,
        get_joint_max_velocities=1,
        get_gains=1,
    )
    assert installed["process_local"] is True
    assert events[0]["version"] == VERSION
    assert events[0]["policy_control_steps_added"] == 0
    assert events[0]["native_view_replaced"] is False
    if cuda:
        assert view.conversions.count("cpu") >= 4


def test_original_initializer_and_joint_positions_are_preserved():
    _, native = classes()
    view = View()
    obj = native(view)
    positions = obj.positions
    install_articulation_dof_host_copy(native)
    obj.initialize()
    assert obj.initial_joint_positions is positions
    np.testing.assert_array_equal(obj.upper_joint_positions, [0.5, 0.04])
    np.testing.assert_array_equal(obj.lower_joint_positions, [-0.5, 0.0])
    replacement = object()
    obj.set_current_joint_positions(replacement)
    assert obj.get_current_joint_positions() is replacement
    assert view is obj._articulation_view


def test_metadata_is_fresh_and_returned_arrays_do_not_mutate_physics():
    _, native = classes()
    view = View()
    obj = native(view)
    install_articulation_dof_host_copy(native)
    first = obj.dof_properties
    first["upper"][0] = 99
    view.values["get_dof_limits"][0][0][1] = 0.6
    second = obj.dof_properties
    assert second["upper"][0] == 0.6
    assert view.values["get_dof_limits"][0][0][1] == 0.6
    assert first["upper"][0] == 99


def test_invalid_physics_handle_does_not_fall_back_to_usd_metadata():
    _, native = classes()
    view = View(valid=False)
    obj = native(view)
    install_articulation_dof_host_copy(native)
    with pytest.raises(ArticulationMetadataInvalid, match="physics handle") as error:
        _ = obj.dof_properties
    assert error.value.category == "native_articulation_metadata_invalid"
    assert not view.calls
    assert obj._articulation_view is view
    assert not hasattr(obj, "initial_joint_positions")


def test_original_getter_exception_is_not_hidden_or_retried():
    _, native = classes()
    view = View()
    failure = RuntimeError("native PhysX getter failed")

    def fail():
        view.calls["get_max_efforts"] += 1
        raise failure

    view.get_max_efforts = fail
    obj = native(view)
    events = []
    install_articulation_dof_host_copy(native, audit=events.append)
    with pytest.raises(RuntimeError) as error:
        _ = obj.dof_properties
    assert error.value is failure
    assert view.calls["get_max_efforts"] == 1
    assert not events
    assert obj._articulation_view is view


def test_idempotent_install_does_not_wrap_again():
    _, native = classes()
    install_articulation_dof_host_copy(native)
    getter = native.dof_properties
    installed = install_articulation_dof_host_copy(native)
    assert installed["already_installed"] is True
    assert native.dof_properties is getter


def test_conflicting_patch_is_rejected():
    _, native = classes()
    native._agentbench_dof_host_copy_version = "different"
    with pytest.raises(ArticulationMetadataInvalid, match="Another"):
        install_articulation_dof_host_copy(native)


def test_non_property_sdk_contract_is_rejected():
    class Unsupported:
        dof_properties = None

    with pytest.raises(ArticulationMetadataInvalid, match="read-only property"):
        install_articulation_dof_host_copy(Unsupported)


def test_unexpected_sdk_view_access_fails_closed():
    _, native = classes()

    def unexpected(self):
        self._articulation_view.set_joint_positions([0.0, 0.0])

    native.dof_properties = property(unexpected)
    view = View()
    obj = native(view)
    install_articulation_dof_host_copy(native)
    with pytest.raises(ArticulationMetadataInvalid, match="Unsupported SDK metadata"):
        _ = obj.dof_properties
    assert not view.calls


def test_unexpected_output_schema_is_rejected():
    _, native = classes()
    native.dof_properties = property(lambda self: np.ones(self.num_dof))
    install_articulation_dof_host_copy(native)
    with pytest.raises(ArticulationMetadataInvalid, match="DOF metadata schema"):
        _ = native(View()).dof_properties
