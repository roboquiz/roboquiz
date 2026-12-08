"""Complete, answer-independent public identities for native milestone VQA.

Native instance labels only occur in the returned *private* binding record.
Projected anchors identify instances; they are not claims of visibility/contact.
The archive loader must supply only images actually present in the frozen context.
"""

from __future__ import annotations

import copy
import re

import numpy as np

from ..process_grounding import _centre, _project
from ..process_semantics import PredicateInterpreter


def _number(label):
    match = re.search(r"(\d+)$", label)
    return int(match.group(1)) if match else -1


def _labels(view):
    return view["frames"][0].get("object_metadata", {})


def native_identity_map(view, task_name):
    """Return a full scene inventory, never the subset needed by legal actions."""
    labels = _labels(view)
    mapping = {}

    def numbered(prefix, public):
        for label in labels:
            if re.fullmatch(prefix + r"\d+", label):
                mapping[label] = public + str(_number(label))

    if task_name == "arrange_largest_number":
        numbered("digit_", "DIGIT_")
        numbered("mat_", "PAD_")
    elif task_name == "imitate_sorting_sequence":
        numbered("t", "OBJECT_")
        numbered("aim", "DEMO_OBJECT_")
        mapping.update(basket0="MAIN_BASKET", basket1="DEMO_BASKET")
    elif task_name == "classify_objects_by_language":
        # Instance order is spatial, not the private category grouping in labels.
        truth = view["truths"][0]
        states = {**truth.get("objects", {}), **truth.get("other_objects", {})}
        objects = [
            label
            for label in labels
            if label not in {"basket0", "basket1", "basket2", "camera_stand"}
        ]
        objects.sort(
            key=lambda label: tuple(
                states.get(label, {}).get("pose", [float("inf")] * 3)[:3]
            )
            + (label,)
        )
        mapping.update(
            {label: f"OBJECT_{index}" for index, label in enumerate(objects)}
        )
        baskets = [
            label for label in ("basket0", "basket1", "basket2") if label in labels
        ]
        baskets.sort(
            key=lambda label: states.get(label, {}).get("pose", [float("inf")])[0]
        )
        mapping.update(
            dict(zip(baskets, ("BASKET_LEFT", "BASKET_MIDDLE", "BASKET_RIGHT")))
        )
    elif task_name == "cover_blocks":
        mapping.update(red="RED_BLOCK", green="GREEN_BLOCK", blue="BLUE_BLOCK")
        numbered("cup", "CUP_")
    elif task_name == "press_by_number":
        mapping.update(
            button0="LEFT_RED_BUTTON", button1="RIGHT_RED_BUTTON", button2="BLUE_BUTTON"
        )
    elif task_name == "insert_key":
        mapping.update(key="KEY", slot="KEY_SLOT")
    elif task_name == "pack_objects_into_box":
        mapping.update(
            {
                label: label.upper()
                for label in ("shoe", "hammer", "car", "electric_toothbrush", "box")
            }
        )
    elif task_name == "store_tools_in_toolbox":
        mapping.update(
            {
                label: label.upper()
                for label in ("tape_measure", "hammer", "pliers", "wrench", "toolbox")
            }
        )
    elif task_name == "play_stacking_toy":
        numbered("block", "TOY_PIECE_")
        mapping.update(stack_base="STACK_BASE")
    elif task_name == "fold_clothes":
        mapping.update(target="GARMENT")
    elif task_name == "hang_mugs":
        numbered("mug", "MUG_")
        mapping.update(cup_holder="MUG_RACK")
    elif task_name == "stack_bowls":
        numbered("bowl", "BOWL_")
        numbered("bowl_", "BOWL_")
    elif task_name == "build_tower":
        numbered("block", "COMPONENT_")
    return {label: public for label, public in mapping.items() if label in labels}


def _images(view):
    """Normalize loader-verified causal public image bindings."""
    result = []
    for frame in view.get("public_frames", []):
        step = frame.get("step_id", frame.get("native_step_id"))
        if type(step) is not int or not 0 <= step < len(view["frames"]):
            continue
        for image in frame.get("images", []):
            if isinstance(image, dict) and image.get("camera"):
                result.append((step, image["camera"], image))
    # Some archive adapters expose normalized bindings as a flat list.
    for image in view.get("public_images", []):
        step = image.get("native_step_id", image.get("step_id"))
        if (
            type(step) is int
            and 0 <= step < len(view["frames"])
            and image.get("camera")
        ):
            result.append((step, image["camera"], image))
    return result


def _anchor(view, label, images, *, token=None, kind="functional", side="passive"):
    anchors = []
    for step, camera, image in images:
        frame, truth = view["frames"][step], view["truths"][step]
        calibration = frame.get("measurements", {}).get("cameras", {}).get(camera)
        if not calibration:
            continue
        try:
            interpreter = PredicateInterpreter(
                frame,
                truth,
                initial_frame=view["frames"][0],
                initial_truth=view["truths"][0],
                particles=view.get("particles"),
            )
            if label == "target" and any(
                item.get("kind") == "Garment" for item in frame.get("particles", [])
            ):
                vertices, _ = interpreter._particle_array(label, "Garment")
                if token is None:
                    point = vertices.mean(axis=0)
                else:
                    ids = (
                        interpreter.metadata(label)
                        .get(side, {})
                        .get(kind, {})
                        .get(token, {})
                        .get("id", [])
                    )
                    if not ids or any(
                        type(index) is not int or index < 0 or index >= len(vertices)
                        for index in ids
                    ):
                        continue
                    point = vertices[ids].mean(axis=0)
                # Cloth particles are live world positions; camera extrinsics
                # use environment coordinates.
                origin = np.asarray(truth.get("environment_origin_world"), dtype=float)
                if origin.shape != (3,):
                    continue
                points = [point - origin]
            elif token is None:
                states = {**truth.get("objects", {}), **truth.get("other_objects", {})}
                point = _centre(frame["object_metadata"][label], states.get(label, {}))
                points = [point] if point is not None else []
            else:
                points, _ = interpreter.points(label, token, kind=kind, side=side)
            for index, point in enumerate(points):
                pixel = _project(point[:3], calibration)
                if pixel is not None:
                    descriptor = {
                        k: image[k]
                        for k in ("sha256", "path", "image_id")
                        if k in image
                    }
                    # A projected coordinate without an immutable image binding
                    # cannot become public identity evidence.
                    if not descriptor.get("sha256"):
                        continue
                    anchors.append(
                        dict(
                            step_id=step,
                            camera=camera,
                            pixel_xy=pixel,
                            point_index=index,
                            image=descriptor,
                        )
                    )
        except (ValueError, TypeError, KeyError, IndexError):
            continue
    # Keep one latest coordinate per camera; all choices are independent of gold.
    return [
        max((a for a in anchors if a["camera"] == camera), key=lambda a: a["step_id"])
        for camera in sorted({a["camera"] for a in anchors})
    ]


def _operators(task, mapping, layout):
    result = copy.deepcopy(task["full_action_schema_templates"])
    for operator in result:
        domain = operator["object_domain"]
        template = domain.get("template", "")
        if template:
            prefixes = re.findall(r"([A-Z_]+)\{i\}", template)
            values = [
                value
                for value in mapping.values()
                if any(re.fullmatch(prefix + r"\d+", value) for prefix in prefixes)
            ]
            operator["object_domain"] = {
                "enum": sorted(
                    set(values),
                    key=lambda value: (re.sub(r"\d+$", "", value), _number(value)),
                )
            }
        for schema in operator["parameter_schema"].get("properties", {}).values():
            if "domain_template" in schema:
                template = schema.pop("domain_template")
                if "PAD_" in template:
                    schema["enum"] = [
                        f"PAD_{index}"
                        for index in range(
                            layout.get(
                                "digit_count",
                                len(
                                    [
                                        v
                                        for v in mapping.values()
                                        if v.startswith("DIGIT_")
                                    ]
                                ),
                            )
                        )
                    ]
                else:
                    schema["enum"] = []
    return result


def build_public(view, task, layout):
    name = task["task"]
    mapping = native_identity_map(view, name)
    images = _images(view)
    objects, targets, reasons = [], [], []
    anchor_map = {}
    for native, public in sorted(mapping.items(), key=lambda item: item[1]):
        anchors = _anchor(view, native, images)
        anchor_map[public] = anchors
        objects.append(
            dict(
                object_id=public,
                description="The scene instance identified by the image anchors.",
                anchor=anchors,
            )
        )
        if not anchors:
            reasons.append("public_identity_anchor_unavailable:" + public)
    operators = _operators(task, mapping, layout)
    target_ids = sorted(
        {
            value
            for operator in operators
            for key, schema in operator["parameter_schema"]
            .get("properties", {})
            .items()
            if key == "target"
            for value in schema.get("enum", [])
        }
    )
    for target in target_ids:
        anchors = anchor_map.get(target, [])
        description = "The target scene instance identified by the image anchors."
        if target == "OTHER_HAND":
            description = "The robot hand opposite the hand that picked up the key; this is a relational robot role."
            anchors = [{"role": "other_robot_hand", "source": "task_instruction"}]
        elif target == "TABLE":
            description = (
                "The visible tabletop; no hidden placement coordinate is specified."
            )
            anchors = [{"role": "visible_tabletop", "source": "task_instruction"}]
        elif target.startswith("TOP_OF_"):
            owners = re.findall(r"COMPONENT_\d+", target)
            anchors = [
                {
                    "owner_id": owner,
                    "owner_anchors": anchor_map.get(owner, []),
                    "region": "top_support",
                }
                for owner in owners
            ]
            description = "The top support region of the listed component instance(s)."
            if not owners or any(not anchor_map.get(owner) for owner in owners):
                anchors = []
        elif target.endswith("_SLOT") and name == "store_tools_in_toolbox":
            token = target.lower()
            anchors = _anchor(view, "toolbox", images, token=token)
            description = (
                "The indicated toolbox slot, identified by its image point anchors."
            )
        elif target.startswith("PEG_"):
            anchors = _anchor(
                view,
                "stack_base",
                images,
                token="pole/" + target.split("_")[-1],
                kind="support",
            )
            description = (
                "The indicated toy peg, identified by its image support-point anchors."
            )
        elif target in ("SHOULDER_REGION", "OPPOSITE_CHEST_REGION"):
            # Garment root is not a cloth-region anchor.
            anchors = []
            region = "shoulder" if target == "SHOULDER_REGION" else "chest"
            try:
                metadata = view["frames"][0]["object_metadata"]["target"]["metadata"]
                tokens = [
                    token
                    for side in ("active", "passive")
                    for token in metadata.get(side, {}).get("functional", {})
                    if region in token
                ]
                for token in sorted(set(tokens)):
                    anchors.extend(_anchor(view, "target", images, token=token))
            except KeyError:
                pass
            description = "The garment region identified by actual captured functional cloth points."
        targets.append(dict(target_id=target, description=description, anchor=anchors))
        if not anchors:
            reasons.append("public_target_anchor_unavailable:" + target)
    for operator in operators:
        if not operator["object_domain"].get("enum"):
            reasons.append("public_object_domain_empty:" + operator["skill"])
        for object_id in operator["object_domain"].get("enum", []):
            if object_id is not None and object_id not in anchor_map:
                reasons.append("public_schema_object_identity_missing:" + object_id)
        for key, schema in operator["parameter_schema"].get("properties", {}).items():
            if "enum" not in schema or not schema["enum"]:
                reasons.append(
                    "public_parameter_domain_unresolved:"
                    + operator["skill"]
                    + ":"
                    + key
                )
    stage_set = set(layout["public_stage_ids"])
    public = dict(
        subtasks=[
            dict(
                subtask_id=row["stage_id"],
                definition_en=row.get(
                    "definition", row.get("public_definition_review_text", "")
                ),
            )
            for row in task["stage_catalogue"]
            if row["stage_id"] in stage_set
        ],
        objects=objects,
        targets=targets,
        operators=operators,
    )
    return (
        public,
        mapping,
        dict(
            status="complete" if not reasons else "blocked",
            reasons=sorted(set(reasons)),
            image_anchor_policy="latest_supplied_causal_image_projection; identity assistance, not an occlusion or contact oracle",
            native_to_public=mapping,
            image_count=len(images),
        ),
    )
