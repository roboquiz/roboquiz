"""Narrow native SDK compatibility repairs, separate from passive capture."""

from __future__ import annotations

from functools import wraps
from pathlib import Path

import numpy as np

from ..storage import file_sha, write_new


def _finite_vector(value, size):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    result = np.asarray(value, dtype=float)
    if result.size != size or not np.isfinite(result).all():
        raise ValueError("Native cloth root pose is unavailable or invalid")
    return result.reshape(size)


def install_garment_pose_compatibility(garment_class, layout, episode_root):
    """Supply the real root pose omitted by the native GPU mesh sampler.

    The installed GarmentObject returns live world vertices but (None, None)
    for its root pose on GPU. Native garment predicates consume that quaternion
    and crash. The CPU sampler already uses get_world_pose for these two fields.
    Preserve both vertex arrays and every non-null native pose, and read the same
    SDK root pose only when a field is missing. This changes no predicate formula,
    threshold, physical state, or number of predicate/sample calls.
    """
    labels = {
        config["label"]
        for group in layout.get("Garment", {}).values()
        for config in group
    }
    if labels:
        original = getattr(garment_class, "sample_mesh_vertices", None)
        if not callable(original) or not callable(
            getattr(garment_class, "get_world_pose", None)
        ):
            raise ValueError("Required native garment pose API is unavailable")
        if not getattr(original, "_agentbench_root_pose_compatibility", False):

            @wraps(original)
            def sample_with_root_pose(self, *args, **kwargs):
                result = original(self, *args, **kwargs)
                if not isinstance(result, (tuple, list)) or len(result) != 4:
                    raise ValueError("Unexpected native garment sampler result")
                vertices_world, vertices_local, position, quaternion = result
                if position is not None and quaternion is not None:
                    return result
                actual_position, actual_quaternion = self.get_world_pose()
                _finite_vector(actual_position, 3)
                q = _finite_vector(actual_quaternion, 4)
                if np.linalg.norm(q) < 1e-8:
                    raise ValueError("Invalid native garment root quaternion")
                return (
                    vertices_world,
                    vertices_local,
                    actual_position if position is None else position,
                    actual_quaternion if quaternion is None else quaternion,
                )

            sample_with_root_pose._agentbench_root_pose_compatibility = True
            # Native reset clears and respawns scene objects. A process-local
            # class wrapper covers those new instances without a reset hook.
            garment_class.sample_mesh_vertices = sample_with_root_pose
    receipt = dict(
        schema="agentbench.native-sdk-repairs.v1",
        repairs=(
            [
                dict(
                    id="garment-gpu-sampler-root-pose.v1",
                    labels=sorted(labels),
                    scope="process-local GarmentObject class, including reset-spawned instances",
                    missing_fields_only=True,
                    source="native GarmentObject.get_world_pose; same root pose source as CPU sampler",
                    vertex_arrays_modified=False,
                    predicate_formula_modified=False,
                    predicate_thresholds_modified=False,
                    physical_steps_added=0,
                )
            ]
            if labels
            else []
        ),
        implementation_sha256=file_sha(Path(__file__)),
    )
    write_new(Path(episode_root) / "private/native_sdk_repairs.json", receipt)
    return receipt
