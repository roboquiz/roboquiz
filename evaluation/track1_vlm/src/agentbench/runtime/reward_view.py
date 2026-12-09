"""Convert measured GPU poses at the native NumPy predicate boundary only."""

from __future__ import annotations
from functools import wraps


def numpy_value(value):
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return value


def is_pose_view(value):
    """This facade or the simulator's copy of it: holds ``manager`` and binds the native helpers to itself."""
    return "manager" in getattr(value, "__dict__", {}) and callable(getattr(type(value), "_pose_helper", None))


class NumpyPoseView:
    """Read-only facade; thresholds, checks, states, and the scene stay native."""

    def __init__(self, manager):
        # Repeated parser initialization/installation must not create helper
        # dispatch loops through another facade's bound wrapper. RoboQuiz's
        # simulator installs its own copy of this facade
        # (env.reward_manager.numpy_pose_view), a different class: unwrap it too.
        while is_pose_view(manager):
            manager = manager.manager
        self.manager = manager

    def get_instance_pose(self, env_idx, label=None, inst_name=None, relative=True):
        types = getattr(self.manager, "instance_type_by_env", None)
        if types is not None:
            name = inst_name or self.manager.get_instance_name(env_idx, label)
            if name and types[env_idx].get(name) == "geometry":
                # Geometry.get_state(relative=True) mixes a CPU USD pose with a
                # CUDA origin in this SDK. Read the exact same world state and
                # perform the subtraction only after both values are on CPU.
                obj = self.manager.get_scene_object(env_idx, name)
                pose = numpy_value(obj.get_state(is_relative=False)["root_pose"])
                position, quaternion = pose[:3].copy(), pose[3:].copy()
                if relative:
                    origin = numpy_value(
                        self.manager.scene_manager.env_origins[env_idx]
                    )
                    position -= origin[:3]
                return position, quaternion
        position, quaternion = self.manager.get_instance_pose(
            env_idx, label=label, inst_name=inst_name, relative=relative
        )
        return numpy_value(position), numpy_value(quaternion)

    def _pose_helper(self, name, *args, **kwargs):
        # Reuse the native Python helper without reimplementing its geometry.
        # A bound manager method would call manager.get_instance_pose internally
        # and bypass this predicate-only CPU/NumPy boundary. Bind only audited
        # read-only helpers to the facade; all other methods remain native-bound.
        helper = getattr(self.manager, name)
        return helper.__func__(self, *args, **kwargs)

    def get_support_points(self, *args, **kwargs):
        return self._pose_helper("get_support_points", *args, **kwargs)

    def get_functional_points(self, *args, **kwargs):
        return self._pose_helper("get_functional_points", *args, **kwargs)

    def __getattr__(self, name):
        return getattr(self.manager, name)


def install_numpy_pose_view(parser_class):
    """Reapply the facade after every native initialize, including a reset."""
    original = parser_class.initialize

    @wraps(original)
    def initialize(self, env):
        result = original(self, env)
        self.layout_manager = NumpyPoseView(self.layout_manager)
        return result

    parser_class.initialize = initialize
