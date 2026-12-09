import numpy as np
from agentbench.runtime.reward_view import NumpyPoseView, install_numpy_pose_view


def test_gpu_conversion_is_limited_to_predicate_pose_reads():
    calls = []

    class Tensor:
        def __init__(self, value):
            self.value = np.asarray(value, dtype=np.float32)

        def detach(self):
            calls.append("detach")
            return self

        def cpu(self):
            calls.append("cpu")
            return self

        def numpy(self):
            calls.append("numpy")
            return self.value.copy()

    class Manager:
        untouched = object()

        def get_instance_pose(self, *args, **kwargs):
            calls.append((args, kwargs))
            return Tensor([1, 2, 3]), Tensor([1, 0, 0, 0])

    manager = Manager()
    view = NumpyPoseView(manager)
    p, q = view.get_instance_pose(0, label="block", relative=True)
    np.testing.assert_array_equal(p, [1, 2, 3])
    np.testing.assert_array_equal(q, [1, 0, 0, 0])
    assert p.dtype == np.float32
    assert view.untouched is manager.untouched
    assert calls.count("cpu") == 2
    assert calls[0] == ((0,), dict(label="block", inst_name=None, relative=True))


def test_geometry_relative_pose_converts_both_devices_before_subtracting():
    from types import SimpleNamespace

    class Geometry:
        def get_state(self, is_relative=False):
            assert is_relative is False
            return {"root_pose": np.array([11, 22, 33, 1, 0, 0, 0], dtype=np.float32)}

    class Manager:
        instance_type_by_env = [{"pad": "geometry"}]
        scene_manager = SimpleNamespace(
            env_origins=[np.array([10, 20, 30], dtype=np.float32)]
        )

        def get_instance_name(self, index, label):
            return "pad"

        def get_scene_object(self, index, name):
            return Geometry()

        def get_instance_pose(self, *args, **kwargs):
            raise AssertionError("broken relative SDK branch must not be called")

    p, q = NumpyPoseView(Manager()).get_instance_pose(0, label="pad")
    np.testing.assert_array_equal(p, [1, 2, 3])
    np.testing.assert_array_equal(q, [1, 0, 0, 0])
    world, _ = NumpyPoseView(Manager()).get_instance_pose(
        0, label="pad", relative=False
    )
    np.testing.assert_array_equal(world, [11, 22, 33])


def test_native_reinitialization_preserves_pose_boundary():
    from types import SimpleNamespace

    class Parser:
        def initialize(self, env):
            self.layout_manager = env.manager
            return "native-result"

    install_numpy_pose_view(Parser)
    parser = Parser()
    first = object()
    second = object()
    assert parser.initialize(SimpleNamespace(manager=first)) == "native-result"
    assert parser.layout_manager.manager is first
    parser.initialize(SimpleNamespace(manager=second))
    assert parser.layout_manager.manager is second
    assert isinstance(parser.layout_manager, NumpyPoseView)


def support_manager():
    """Native-shaped read-only helpers with a deliberately broken device path."""
    from types import SimpleNamespace

    class Tensor:
        def __init__(self, value):
            self.value = np.asarray(value, dtype=np.float32)

        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self.value.copy()

    class Geometry:
        def get_state(self, is_relative=False):
            assert is_relative is False
            return {"root_pose": Tensor([11, 22, 33, np.sqrt(0.5), 0, 0, np.sqrt(0.5)])}

    class Manager:
        instance_type_by_env = [{"pad": "geometry"}]
        scene_manager = SimpleNamespace(env_origins=[Tensor([10, 20, 30])])

        def __init__(self):
            self.helper_receivers = []

        def get_instance_name(self, env_idx, label):
            return "pad"

        def get_scene_object(self, env_idx, inst_name):
            return Geometry()

        def get_instance_pose(self, *args, **kwargs):
            raise RuntimeError("Native relative geometry pose mixes CPU and CUDA")

        def to_transformation_matrix(self, position, rotation):
            w, x, y, z = rotation
            matrix = np.eye(4, dtype=np.float32)
            matrix[:3, :3] = [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ]
            matrix[:3, 3] = position
            return matrix

        def get_support_points(
            self,
            tag,
            type,
            config=None,
            ret="list",
            obj_name=None,
            env_idx=None,
            default_pos=None,
            default_ori=None,
            usd_path=None,
        ):
            self.helper_receivers.append(self)
            row = config.get(type, {}).get("support", {}).get(tag)
            if row is None:
                return [], []
            centers, radius = row["center"], row["radius"]
            if len(centers) != len(radius):
                return None
            if default_pos is None or default_ori is None:
                default_pos, default_ori = self.get_instance_pose(
                    inst_name=obj_name, env_idx=env_idx
                )
            matrix = self.to_transformation_matrix(default_pos, default_ori)
            points = []
            for local in centers:
                pose = matrix @ self.to_transformation_matrix(local[:3], local[3:])
                points.append(pose if ret == "matrix" else pose[:3, 3].tolist())
            return points, radius

        def get_functional_points(
            self, tag, type, config=None, ret="list", obj_name=None, env_idx=None
        ):
            self.helper_receivers.append(self)
            row = config.get(type, {}).get("functional", {}).get(tag)
            if row is None:
                return []
            position, rotation = self.get_instance_pose(
                inst_name=obj_name, env_idx=env_idx
            )
            matrix = self.to_transformation_matrix(position, rotation)
            return [
                (matrix @ self.to_transformation_matrix(pose[:3], pose[3:]))[
                    :3, 3
                ].tolist()
                for pose in row["frame"]
            ]

    return Manager()


def test_support_helper_uses_actual_relative_pose_rotation_and_native_radius():
    import pytest

    manager = support_manager()
    view = NumpyPoseView(manager)
    radius = [0.1, 0.25]
    config = {
        "passive": {
            "support": {
                "slot": {
                    "center": [[2, 0, 0, 1, 0, 0, 0], [-1, 2, 0, 1, 0, 0, 0]],
                    "radius": radius,
                }
            }
        }
    }
    args = dict(tag="slot", type="passive", config=config, obj_name="pad", env_idx=0)
    with pytest.raises(RuntimeError, match="mixes CPU and CUDA"):
        manager.get_support_points(**args)
    points, returned_radius = view.get_support_points(**args)
    np.testing.assert_allclose(points, [[1, 4, 3], [-1, 1, 3]], atol=1e-6)
    assert returned_radius is radius
    assert manager.helper_receivers[-1] is view
    assert manager.get_support_points.__self__ is manager
    assert view.to_transformation_matrix.__self__ is manager


def test_support_helper_preserves_supplied_pose_ret_and_invalid_metadata():
    manager = support_manager()
    view = NumpyPoseView(manager)
    config = {
        "active": {
            "support": {"slot": {"center": [[2, 0, 0, 1, 0, 0, 0]], "radius": [0.2]}}
        }
    }
    args = dict(
        tag="slot",
        type="active",
        config=config,
        obj_name="pad",
        env_idx=0,
        default_pos=[8, 9, 10],
        default_ori=[1, 0, 0, 0],
        ret="matrix",
    )
    actual, actual_radius = view.get_support_points(**args)
    expected, expected_radius = manager.get_support_points(**args)
    np.testing.assert_allclose(actual, expected)
    assert actual_radius is expected_radius
    assert view.get_support_points(**dict(args, tag="absent")) == ([], [])
    config["active"]["support"]["slot"]["radius"] = []
    assert view.get_support_points(**args) is None


def test_functional_helper_nested_pose_read_uses_the_same_facade_boundary():
    manager = support_manager()
    view = NumpyPoseView(manager)
    config = {"active": {"functional": {"peg": {"frame": [[2, 0, 0, 1, 0, 0, 0]]}}}}
    result = view.get_functional_points(
        "peg", "active", config, obj_name="pad", env_idx=0
    )
    np.testing.assert_allclose(result, [[1, 4, 3]], atol=1e-6)
    assert manager.helper_receivers[-1] is view
    assert manager.get_functional_points.__self__ is manager


def test_repeated_facade_wrapping_does_not_rebind_a_wrapper_recursively():
    manager = support_manager()
    view = NumpyPoseView(NumpyPoseView(manager))
    config = {"active": {"functional": {"peg": {"frame": [[2, 0, 0, 1, 0, 0, 0]]}}}}
    assert view.manager is manager
    np.testing.assert_allclose(
        view.get_functional_points("peg", "active", config, obj_name="pad", env_idx=0),
        [[1, 4, 3]],
        atol=1e-6,
    )


def test_the_simulators_own_facade_is_unwrapped_not_nested():
    """RoboQuiz's Func_Parser.initialize wraps the layout manager in its own copy of this class; wrapping that
    copy again made get_functional_points recurse forever (hang_mugs is_functional_point_not_moved)."""
    import pytest

    class SimulatorView:  # same shape as simulator/env/reward_manager/numpy_pose_view.NumpyPoseView
        def __init__(self, manager):
            self.manager = manager

        def _pose_helper(self, name, *args, **kwargs):
            return getattr(self.manager, name).__func__(self, *args, **kwargs)

        def get_functional_points(self, *args, **kwargs):
            return self._pose_helper("get_functional_points", *args, **kwargs)

        def __getattr__(self, name):
            return getattr(self.manager, name)

    manager = support_manager()
    view = NumpyPoseView(SimulatorView(manager))
    assert view.manager is manager
    config = {"passive": {"functional": {"rim": {"frame": [[0.1, 0, 0, 1, 0, 0, 0]]}}}}
    points = view.get_functional_points("rim", "passive", config=config, obj_name="pad", env_idx=0)
    assert points[0] == pytest.approx([1.0, 2.1, 3.0])
    assert manager.helper_receivers == [view]
