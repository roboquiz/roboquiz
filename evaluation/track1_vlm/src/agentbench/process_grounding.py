"""Public instance and affordance identities from supplied causal images.

This is declared identity assistance, not a visibility or goal-validity oracle.
The complete metadata vocabulary is independent of legal action references.
"""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path

import numpy as np

from .geometry import rotate
from .process_questions import validate_public_prefix
from .process_semantics import PredicateInterpreter
from .storage import fingerprint, read_json

VERSION = "agentbench.process-grounding.v1"
PUBLIC_ANCHOR_POLICY = "latest_per_camera_projected_point_bbox_centroid.v1"


def _project(point, calibration):
    transform = np.asarray(calibration["T_environment_camera_opencv"], dtype=float)
    intrinsic = np.asarray(calibration["intrinsic_matrix"], dtype=float)
    if transform.shape != (4, 4) or intrinsic.shape != (3, 3):
        raise ValueError("invalid_grounding_calibration")
    camera = np.linalg.solve(transform, np.r_[point, 1.0])[:3]
    if not np.isfinite(camera).all() or camera[2] <= 0:
        return None
    uvw = intrinsic @ camera
    if not np.isfinite(uvw).all() or uvw[2] == 0:
        return None
    u, v = (uvw[:2] / uvw[2]).tolist()
    h, w, _ = calibration["image_shape_hwc"]
    return [round(u, 1), round(v, 1)] if 0 <= u < w and 0 <= v < h else None


def _centre(entry, state):
    if state.get("exists") is not True:
        return None
    pose = np.asarray(state.get("pose"), dtype=float)
    if pose.shape != (7,) or not np.isfinite(pose).all():
        return None
    vertices = (
        entry.get("metadata", {})
        .get("geometry", {})
        .get("oriented_bbox", {})
        .get("vertices")
    )
    if vertices is None:
        return pose[:3]
    vertices = np.asarray(vertices, dtype=float)
    scale = np.asarray(
        entry.get("instance_config", {}).get(
            "scale", entry.get("declared_config", {}).get("scale", [1, 1, 1])
        ),
        dtype=float,
    )
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
        raise ValueError("invalid_grounding_bbox")
    midpoint = (vertices.min(axis=0) + vertices.max(axis=0)) * 0.5 * scale
    return pose[:3] + np.asarray(rotate(pose[3:].tolist(), midpoint.tolist()))


def _anchors(points, frame):
    rows = []
    for camera in sorted({image["camera"] for image in frame["images"]}):
        calibration = frame["measurements"]["cameras"][camera]
        for index, point in enumerate(points):
            uv = _project(np.asarray(point)[:3], calibration)
            if uv is not None:
                rows.append(
                    dict(
                        step=frame["step_id"],
                        camera=camera,
                        point_index=index,
                        pixel_xy=uv,
                    )
                )
    return rows


def _token_values(records, key):
    tokens = {row["token"] for row in records}
    if key == "slot":
        return sorted(token for token in tokens if "slot" in token)
    if key == "pole":
        return sorted(token for token in tokens if re.fullmatch(r"pole/\d+", token))
    if key == "cell":
        return sorted(
            {
                int(token.split("/")[1])
                for token in tokens
                if re.fullmatch(r"cell/\d+", token)
            }
        )
    if key == "tag":
        return sorted({row["token"] for row in records if row["joint_affordance"]})
    if key in {"functional_tag", "support_tag", "point"}:
        return sorted(tokens)
    return None


def _public_anchors(anchors):
    """At most three causal anchors, summarizing the latest point set per view."""
    result = []
    for camera in sorted({row["camera"] for row in anchors}):
        latest = max(row["step"] for row in anchors if row["camera"] == camera)
        points = np.asarray(
            [
                row["pixel_xy"]
                for row in anchors
                if row["camera"] == camera and row["step"] == latest
            ],
            dtype=float,
        )
        result.append(
            dict(
                step=latest,
                camera=camera,
                pixel_centroid_xy=np.round(points.mean(axis=0), 1).tolist(),
                pixel_bbox_xyxy=np.round(
                    np.r_[points.min(axis=0), points.max(axis=0)], 1
                ).tolist(),
                projected_point_count=len(points),
            )
        )
    return result


def ground_scene(episode, prefix, public_operators):
    """Return a public catalogue plus PRIVATE reversible identity bindings.

    ``mapping`` maps object labels only. Affordance tokens stay canonical, so a
    token named ``slot`` cannot be accidentally remapped as an object label.
    Missing point readback or projection is recorded without a fabricated pixel.
    The calling assembler must reject references needing unavailable grounding.
    """
    prefix = validate_public_prefix(prefix)
    root = Path(episode).resolve(strict=True)
    mapping, objects, affordances = {}, {}, {}
    issues = []
    for public_frame in prefix["frames"]:
        step = public_frame["step_id"]
        frame = read_json(root / "private/process_trace" / f"step-{step:06d}.json")
        if frame.get("native_step_id") != step:
            raise ValueError("grounding_frame_identity_mismatch")
        descriptor = frame["truth"]
        path = root / descriptor["path"]
        if (
            Path(descriptor["path"]).is_absolute()
            or ".." in Path(descriptor["path"]).parts
            or not path.resolve(strict=True).is_relative_to(root)
        ):
            raise ValueError("grounding_truth_path_escaped_episode")
        truth = read_json(path)
        interpreter = PredicateInterpreter(frame, truth)
        states = {**truth.get("objects", {}), **truth.get("other_objects", {})}
        for label, entry in sorted(frame["object_metadata"].items()):
            opaque = "obj_" + fingerprint([prefix["episode_id"], label])[:12]
            point = _centre(entry, states.get(label, {}))
            anchors = _anchors([point], public_frame) if point is not None else []
            if anchors:
                mapping[label] = opaque
                row = objects.setdefault(
                    label,
                    dict(
                        object_id=opaque,
                        first_seen_step=step,
                        kind=entry["kind"],
                        anchors=[],
                    ),
                )
                row["anchors"].extend(anchors)
            metadata = entry.get("metadata", {})
            for side in ("active", "passive"):
                for kind in ("functional", "support"):
                    for token, info in sorted(
                        metadata.get(side, {}).get(kind, {}).items()
                    ):
                        if not isinstance(info, dict):
                            raise ValueError("invalid_grounding_affordance_metadata")
                        key = (label, side, kind, token)
                        row = affordances.setdefault(
                            key,
                            dict(
                                owner_label=label,
                                object_id=opaque,
                                side=side,
                                kind=kind,
                                token=token,
                                joint_affordance=bool(info.get("parent_joint")),
                                anchors=[],
                                coordinate_source="captured native functional/support inputs",
                                unavailable_reasons=[],
                            ),
                        )
                        try:
                            points, _ = interpreter.points(
                                label, token, kind=kind, side=side
                            )
                            row["anchors"].extend(_anchors(points, public_frame))
                        except (
                            KeyError,
                            IndexError,
                            TypeError,
                            ValueError,
                            RuntimeError,
                        ) as error:
                            row["unavailable_reasons"].append(type(error).__name__)
    records = list(affordances.values())
    public_objects = []
    for label in sorted(objects, key=lambda value: objects[value]["object_id"]):
        row = objects[label]
        details = [
            dict(
                side=a["side"],
                kind=a["kind"],
                token=a["token"],
                anchors=_public_anchors(a["anchors"]),
                point_evidence="projected" if a["anchors"] else "unavailable",
            )
            for a in records
            if a["owner_label"] == label
        ]
        description = (
            "Identity assistance: physical instance of kind "
            + row["kind"]
            + "; projected centre anchors "
            + json.dumps(_public_anchors(row["anchors"]), separators=(",", ":"))
            + "; complete captured affordance identifiers "
            + json.dumps(details, separators=(",", ":"))
            + ". Each view retains its latest supplied anchor; centroid and 2D bbox summarize the projected point set, not a single functional point or a visible object silhouette. Projection is not an assertion of unobstructed visibility. Tokens identify physical affordances, not valid task actions. Cell integer i denotes support token cell/i; pole tokens denote their projected support points."
        )
        public_objects.append(
            dict(
                object_id=row["object_id"],
                first_seen_step=row["first_seen_step"],
                description=description,
            )
        )
    operators = copy.deepcopy(public_operators)
    parameter_tokens = {}

    def constrain(schema, key=None):
        if (
            key in {"target", "object", "reference_object"}
            and schema.get("type") == "string"
        ):
            values = sorted(mapping.values())
        else:
            values = _token_values(records, key)
        if values is not None:
            existing = schema.get("enum")
            if existing is not None:
                values = [value for value in values if value in existing]
            if values:
                schema["enum"] = values
                parameter_tokens[key] = values
            else:
                issues.append("parameter_vocabulary_unavailable:" + str(key))
        for child_key, child in schema.get("properties", {}).items():
            constrain(child, child_key)
        for branch in ("oneOf", "anyOf"):
            for child in schema.get(branch, []):
                constrain(child, key)

    for operator in operators:
        constrain(operator["parameter_schema"])
    return dict(
        schema=VERSION,
        public_objects=public_objects,
        mapping=mapping,
        operators=operators,
        parameter_tokens=parameter_tokens,
        parameter_grounding=records,
        instance_grounding=list(objects.values()),
        public_anchor_policy=PUBLIC_ANCHOR_POLICY,
        issues=sorted(set(issues)),
        identity_assistance=True,
        visibility_asserted=False,
    )


def remap_action(action, mapping):
    """Remap only instance-valued fields; canonical affordance tokens survive."""
    result = copy.deepcopy(action)
    if isinstance(result.get("object"), str):
        result["object"] = mapping.get(result["object"], result["object"])
    if isinstance(result.get("parameter"), dict):
        for key in ("target", "object", "reference_object"):
            value = result["parameter"].get(key)
            if isinstance(value, str):
                result["parameter"][key] = mapping.get(value, value)
    return result


def action_has_grounding(action, grounding):
    """Require image anchors for each instance and referenced spatial token.

    This checks identity correspondence only, never whether an action is legal.
    Nonspatial signature constants such as sleeve side or stack strategy remain
    the responsibility of the public operator schema.
    """
    objects = {row["object_id"] for row in grounding["public_objects"]}
    if action.get("object") is not None and action["object"] not in objects:
        return False
    parameters = action.get("parameter")
    if not isinstance(parameters, dict):
        return True
    for key in ("target", "object", "reference_object"):
        if key in parameters and parameters[key] not in objects:
            return False
    for key in (
        "slot",
        "pole",
        "cell",
        "tag",
        "functional_tag",
        "support_tag",
        "point",
    ):
        if key not in parameters:
            continue
        token = f"cell/{parameters[key]}" if key == "cell" else parameters[key]
        owner = (
            action.get("object")
            if key == "tag"
            else parameters.get("target", action.get("object"))
        )
        if not any(
            row["object_id"] == owner and row["token"] == token and row["anchors"]
            for row in grounding["parameter_grounding"]
        ):
            return False
    return True
