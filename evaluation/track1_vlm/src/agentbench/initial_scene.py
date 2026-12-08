"""Measured reset facts, independent of any layout's previous grading answers."""

from __future__ import annotations

import copy
import math
import posixpath
from pathlib import Path

import numpy as np

from .geometry import actual_centers, rotate
from .qualification import fullsnapshot_binding
from .storage import file_sha, fingerprint, read_json

AUTO_ELIGIBILITY = read_json(
    Path(__file__).parent / "data/initial_perception_rules.v1.json"
)["auto_eligibility"]


class SceneFactMissing(ValueError):
    """A truth dependency is unknown; never substitute an old layout answer."""

    def __init__(self, reason, *, labels=()):
        super().__init__(reason)
        self.reason = reason
        self.labels = list(labels)


def normalize_visual_usd_path(value):
    """Return a complete Assets-relative path without host-specific prefixes.

    This is lexical normalization of a captured asset reference, not a local
    filesystem lookup. Unrecognized roots and paths escaping Assets cannot
    match a reviewed material variant.
    """
    if not isinstance(value, str) or not value or "\\" in value or "\x00" in value:
        return None
    for prefix in ("$Robodojo_ASSETS/", "${Robodojo_ASSETS}/"):
        if value.startswith(prefix):
            relative = posixpath.normpath(value[len(prefix) :].lstrip("/"))
            break
    else:
        normalized = posixpath.normpath(value)
        if normalized.startswith("/"):
            marker = "/Assets/"
            # An embedded Assets directory makes the root ambiguous; dropping
            # its prefix could alias an unreviewed file to a reviewed variant.
            if marker not in normalized or normalized.split("/").count("Assets") != 1:
                return None
            relative = normalized.split(marker, 1)[1]
        elif normalized.startswith("Assets/"):
            relative = normalized[len("Assets/") :]
        else:
            relative = normalized
    if (
        relative.startswith(("/", "../"))
        or relative in {".", ".."}
        or "$" in relative
        or len(relative.split("/")) < 2
    ):
        return None
    return relative


def _visual_variant_records(record):
    variants = record.get("visual_variants", [])
    if not isinstance(variants, list):
        raise SceneFactMissing("invalid_initial_asset_visual_variants")
    by_path = {}
    for variant in variants:
        if not isinstance(variant, dict) or not isinstance(variant.get("traits"), dict):
            raise SceneFactMissing("invalid_initial_asset_visual_variant")
        path = normalize_visual_usd_path(variant.get("visual_usd_path"))
        if path is None:
            raise SceneFactMissing("invalid_initial_asset_visual_variant_path")
        if path in by_path:
            raise SceneFactMissing("duplicate_initial_asset_visual_variant")
        by_path[path] = variant
    return by_path


def _garment_visual_override(obj):
    visual = obj.get("instance_config", {}).get("visual", {})
    return (
        obj["kind"] == "Garment"
        and isinstance(visual, dict)
        and "visual_usd_path" in visual
    )


def bound_file(root, descriptor):
    relative = descriptor.get("path")
    if (
        not isinstance(relative, str)
        or Path(relative).is_absolute()
        or ".." in Path(relative).parts
    ):
        raise SceneFactMissing("initial_evidence_path_invalid")
    root = Path(root).resolve()
    path = root / relative
    if any(p.is_symlink() for p in (path, *path.parents)) or not path.is_file():
        raise SceneFactMissing("initial_evidence_file_missing")
    if not path.resolve().is_relative_to(root) or file_sha(path) != descriptor.get(
        "sha256"
    ):
        raise SceneFactMissing("initial_evidence_hash_mismatch")
    return path


class SceneFacts:
    """Current initial measurements plus independently proven visual capabilities."""

    def __init__(self, snapshot, assets, *, visual_review=None):
        if visual_review is not None:
            raise ValueError(
                "Initial review requires question and compiler bindings; use compile_initial_snapshot"
            )
        self.snapshot = snapshot
        self.task_name = snapshot.task_name
        self.instruction = snapshot.public["instruction"]
        self.root = Path(snapshot.public_root).parent
        self.objects = {}
        self.assets_geometry = {
            (a["kind"], a["category"], a["category_idx"]): copy.deepcopy(a)
            for a in assets
        }
        self.visual = {}
        self.visual_receipt = {}
        self.visual_review = visual_review
        self.queried_traits = set()
        self.queried_capabilities = set()
        self.source_proof = self._verify_source()
        self.provenance = copy.deepcopy(self.source_proof)
        contract_path = self.root / "private/process_capture_contract.json"
        frame_path = self.root / "private/process_trace/step-000000.json"
        if not contract_path.is_file() or not frame_path.is_file():
            raise SceneFactMissing("current_reset_process_metadata_missing")
        self.contract = read_json(contract_path)
        self.frame = read_json(frame_path)
        if (
            any(
                d.get("episode_id") != snapshot.episode_id
                or d.get("task_name") != self.task_name
                for d in (self.contract, self.frame)
            )
            or self.frame.get("native_step_id") != 0
        ):
            raise SceneFactMissing("current_reset_process_identity_mismatch")
        measured = read_json(bound_file(self.root, self.frame["truth"]))
        self.measured_truth = measured
        if measured.get("objects") != snapshot.private.get("objects"):
            raise SceneFactMissing("initial_process_truth_differs_from_snapshot")
        self.registration = copy.deepcopy(self.contract["native_reward_registration"])
        self.task_state = copy.deepcopy(self.frame.get("task_state", {}))
        centers = actual_centers(
            snapshot.private["layout"], snapshot.private["objects"], assets
        )
        for label, meta in self.frame["object_metadata"].items():
            config = meta["instance_config"]
            state = measured["objects"].get(label) or measured.get(
                "other_objects", {}
            ).get(label)
            if not state or state.get("exists") is not True:
                continue
            pose = state.get("pose")
            if (
                not isinstance(pose, list)
                or len(pose) != 7
                or not all(math.isfinite(v) for v in pose)
            ):
                raise SceneFactMissing("current_object_pose_missing", labels=[label])
            center = centers.get(label, {}).get("center_m")
            self.objects[label] = dict(
                kind=meta["kind"],
                category=config["category"],
                category_idx=config["category_idx"],
                pose=copy.deepcopy(pose),
                center_m=center or copy.deepcopy(pose[:3]),
                center_verified=center is not None,
                scale=copy.deepcopy(config.get("scale", [1, 1, 1])),
                metadata=copy.deepcopy(meta["metadata"]),
                instance_config=copy.deepcopy(config),
                semantic={},
            )
        self.provenance.update(
            contract_sha256=file_sha(contract_path),
            initial_frame_sha256=file_sha(frame_path),
        )
        self._load_visual()
        self._populate_semantics()
        self.provenance["scene_facts_sha256"] = fingerprint(self.objects)

    def _verify_source(self):
        path = self.root / "private/native_sources.json"
        if not path.is_file():
            raise SceneFactMissing("native_source_archive_missing")
        receipt = read_json(path)
        source_name = f"task/RoboDojo/tasks/{self.task_name}.py"
        descriptor = receipt.get("source_archive", {}).get(source_name)
        if not descriptor or receipt.get("python_source_sha256", {}).get(
            source_name
        ) != descriptor.get("sha256"):
            raise SceneFactMissing("native_task_source_receipt_invalid")
        source = bound_file(self.root, descriptor)
        registry = read_json(Path(__file__).parent / "data/initial_task_rules.v2.json")
        if registry.get("tasks", {}).get(self.task_name, {}).get(
            "source_sha256"
        ) != file_sha(source):
            raise SceneFactMissing("unsupported_native_task_source_version")
        return dict(
            task_source_sha256=file_sha(source),
            native_source_receipt_sha256=file_sha(path),
            snapshot_sha256=fullsnapshot_binding(self.snapshot),
            measured_truth_sha256=fingerprint(self.snapshot.private),
            source_path=source_name,
        )

    def _load_visual(self):
        # The runtime descriptor and independently reviewed visual facts are
        # parsed by the visual evidence module, once its schema is validated.
        path = self.root / "private/initial_visual_evidence.json"
        if path.is_file():
            from .runtime.initial_visual_capture import read_initial_visual_evidence

            self.visual, self.visual_receipt = read_initial_visual_evidence(
                self.root, episode_id=self.snapshot.episode_id
            )
            self.provenance["visual_evidence_sha256"] = file_sha(path)

    def _populate_semantics(self):
        """Source-index semantics are separate from whether pixels reveal them."""
        renames = {
            "garage": "figurine",
            "car": "toy_car",
            "test_tube": "tube",
            "t_cushion": "T_pad",
            "t": "T_block",
            "SpringButton": "button",
            "test_tube_slot": "tube_rack",
            "broom_shovel": "dustpan",
        }
        for obj in self.objects.values():
            cat, idx = obj["category"], obj["category_idx"]
            sem = obj["semantic"]
            if _garment_visual_override(obj):
                # Even a malformed/unknown override invalidates a previously
                # populated or globally registered garment color.
                sem.pop("color", None)
            sem["kind"] = renames.get(cat, cat)
            if cat == "number":
                sem["digit"] = idx % 10
                sem["symbol"] = str(idx % 10)
            elif cat == "number_card":
                sem["digit"] = idx
                sem["symbol"] = str(idx)
            elif cat in {"plus", "minus", "multiplication", "division", "equal"}:
                sem["symbol"] = {
                    "plus": "+",
                    "minus": "-",
                    "multiplication": "*",
                    "division": "/",
                    "equal": "=",
                }[cat]
            obj["verified_semantic_traits"] = [k for k in sem if k != "kind"]
        path = Path(__file__).parent / "data/initial_asset_semantics.v1.json"
        registry = read_json(path)
        if registry.get("schema") != "agentbench.initial-asset-semantics.v1":
            raise SceneFactMissing("unsupported_initial_asset_semantics_registry")
        for obj in self.objects.values():
            matches = [
                row
                for row in registry["assets"]
                if (
                    row["kind"],
                    row["category"],
                    row["category_idx"],
                    row["metadata_fingerprint"],
                )
                == (
                    obj["kind"],
                    obj["category"],
                    obj["category_idx"],
                    fingerprint(obj["metadata"]),
                )
            ]
            if len(matches) > 1:
                raise SceneFactMissing("duplicate_initial_asset_semantics")
            if matches:
                # The mesh identity fixes shape. A garment's visual override
                # independently selects appearance and must match its review.
                record = matches[0]
                variants = _visual_variant_records(record)
                traits = copy.deepcopy(record["traits"])
                variant_source = {}
                if _garment_visual_override(obj):
                    traits.pop("color", None)
                    raw_path = obj["instance_config"]["visual"]["visual_usd_path"]
                    visual_path = normalize_visual_usd_path(raw_path)
                    variant = variants.get(visual_path)
                    if variant is not None:
                        traits.update(copy.deepcopy(variant["traits"]))
                    variant_source = dict(
                        visual_usd_path=visual_path,
                        visual_variant_sha256=(
                            fingerprint(variant) if variant is not None else None
                        ),
                    )
                obj["semantic"].update(traits)
                obj["verified_semantic_traits"] += list(traits)
                obj["semantic_source"] = dict(
                    registry_sha256=file_sha(path),
                    record_sha256=fingerprint(record),
                    **variant_source,
                )
        self._apply_state_facts()

    def _apply_state_facts(self):
        """Initial states fixed by the task's initialization (one table per task)."""
        path = Path(__file__).parent / "data/initial_state_facts.v1.json"
        table = read_json(path)
        if table.get("schema") != "agentbench.initial-state-facts.v1":
            raise SceneFactMissing("unsupported_initial_state_facts")
        for rule in table["tasks"].get(self.task_name, []):
            select = rule["select"]
            for label, obj in self.objects.items():
                if (
                    ("label" in select and label != select["label"])
                    or ("kind" in select and obj["kind"] != select["kind"])
                    or ("category" in select and obj["category"] != select["category"])
                ):
                    continue
                for trait, value in rule["traits"].items():
                    obj["semantic"][trait] = value
                    if trait not in obj["verified_semantic_traits"]:
                        obj["verified_semantic_traits"].append(trait)
                obj.setdefault("state_fact_source", dict(table_sha256=file_sha(path)))

    def labels(self, *, category=None, prefix=None, kind=None):
        categories = {category} if isinstance(category, str) else set(category or [])
        return [
            name
            for name, obj in sorted(self.objects.items())
            if (not categories or obj["category"] in categories)
            and (prefix is None or name.startswith(prefix))
            and (kind is None or obj["kind"] == kind)
        ]

    def require(self, label):
        if label not in self.objects:
            raise SceneFactMissing("current_object_missing", labels=[label])
        return self.objects[label]

    def trait(self, label, name):
        self.queried_traits.add((label, name))
        obj = self.require(label)
        if name not in obj["semantic"]:
            raise SceneFactMissing(
                f"asset_semantic_trait_missing:{name}", labels=[label]
            )
        return obj["semantic"][name]

    def pose(self, label):
        return copy.deepcopy(self.require(label)["pose"])

    def center(self, label):
        obj = self.require(label)
        if not obj["center_verified"]:
            raise SceneFactMissing("verified_geometric_center_missing", labels=[label])
        return copy.deepcopy(obj["center_m"])

    def projected(self, label, view="cam_head"):
        camera = self.snapshot.public["measurements"]["cameras"][view]
        point = np.asarray(self.require(label)["center_m"] + [1.0])
        optical = np.linalg.solve(
            np.asarray(camera["T_environment_camera_opencv"]), point
        )[:3]
        if optical[2] <= 0:
            raise SceneFactMissing("object_behind_camera", labels=[label])
        p = np.asarray(camera["intrinsic_matrix"]) @ optical
        return (p[:2] / p[2]).tolist()

    def head_order(self, labels, axis=0):
        labels = list(labels)
        if len(set(labels)) != len(labels):
            raise SceneFactMissing("repeated_order_object")
        points = {label: self.projected(label)[axis] for label in labels}
        result = sorted(labels, key=lambda label: (points[label], label))
        if any(points[b] - points[a] <= 2.0 for a, b in zip(result, result[1:])):
            raise SceneFactMissing("ambiguous_image_order_within_2px", labels=labels)
        return result

    def relative(self, a, b, axis="x"):
        index = {"x": 0, "y": 1}[axis]
        delta = self.projected(a)[index] - self.projected(b)[index]
        if abs(delta) <= 2.0:
            raise SceneFactMissing(
                "ambiguous_relative_position_within_2px", labels=[a, b]
            )
        return (
            ("left" if delta < 0 else "right")
            if axis == "x"
            else ("above" if delta < 0 else "below")
        )

    def upright(self, label, *, axis=(0, 0, 1), threshold_degrees=15):
        world = rotate(self.pose(label)[3:], axis)
        angle = math.degrees(
            math.acos(max(-1.0, min(1.0, world[2] / np.linalg.norm(world))))
        )
        if angle <= threshold_degrees:
            return "upright"
        if angle >= 180 - threshold_degrees:
            return "inverted"
        if abs(angle - 90) <= threshold_degrees:
            return "sideways"
        return "tilted"

    def visibility(self, label, view="any", trait="visible"):
        self.require(label)
        self.queried_capabilities.add((label, view, trait))
        machine = self.machine_visibility(label, view, trait)
        rows = [
            row
            for annotation in (self.visual_review or {}).get("questions", {}).values()
            for row in annotation.get("observations", [])
            if row["label"] == label
            and row["trait"] == trait
            and (view == "any" or row["view"] == view)
        ]
        views = [row["view"] for row in self.snapshot.public["images"]]
        if any(row["value"] is True for row in rows):
            return True if machine is not False else None
        if view != "any" and any(row["value"] is False for row in rows):
            return False if machine is not True else None
        if set(views) <= {row["view"] for row in rows if row["value"] is False}:
            return False if machine is not True else None
        return machine

    def machine_visibility(self, label, view="any", trait="visible"):
        """Automatic visibility from instance-mask pixel counts.

        ``visible`` needs ``visible_min_pixels`` in one view. ``readable`` and
        semantic traits need ``attribute_min_pixels`` in one view, and a
        semantic trait must also have a known asset value. Missing capture or
        an unknown trait value is None.
        """
        obj = self.require(label)
        if not self.visual_receipt.get("verified"):
            return None
        if trait not in ("visible", "readable") and trait not in obj["semantic"]:
            return None
        floor = (
            AUTO_ELIGIBILITY["visible_min_pixels"]
            if trait == "visible"
            else AUTO_ELIGIBILITY["attribute_min_pixels"]
        )
        views = (
            [row["view"] for row in self.snapshot.public["images"]]
            if view == "any"
            else [view]
        )
        values = []
        for name in views:
            camera = self.visual.get("cameras", {}).get(name, {})
            row = camera.get("objects", {}).get(label, {})
            if (
                camera.get("synchronization", {}).get("status") != "captured"
                or row.get("status") != "captured"
            ):
                values.append(None)
                continue
            values.append(row["visible_pixel_count"] >= floor)
        return (
            True
            if True in values
            else False if values and all(v is False for v in values) else None
        )

    def apply_review(self, review, *, items, bindings):
        """Validate the current question/source binding before merging traits."""
        from .qualification import validate_initial_review

        review = validate_initial_review(
            review, self.snapshot, items, bindings=bindings
        )
        self.visual_review = copy.deepcopy(review)
        traits = {}
        for annotation in review.get("questions", {}).values():
            for row in annotation.get("traits", []):
                key = row["label"], row["trait"]
                if key in traits and traits[key] != row["value"]:
                    raise SceneFactMissing(
                        "inconsistent_review_traits", labels=[row["label"]]
                    )
                traits[key] = row["value"]
        for (label, trait), value in traits.items():
            obj = self.require(label)
            sem = obj["semantic"]
            generic_kind = trait == "kind" and trait not in obj.get(
                "verified_semantic_traits", []
            )
            if (
                trait in sem
                and not generic_kind
                and (type(sem[trait]) is not type(value) or sem[trait] != value)
            ):
                raise SceneFactMissing(
                    "review_conflicts_with_verified_asset_trait", labels=[label]
                )
            sem[trait] = value

    def predicate(self, name, args):
        from .process_semantics import PredicateInterpreter

        result = PredicateInterpreter(self.frame, self.measured_truth).evaluate(
            name, args
        )
        if result.value is None:
            raise SceneFactMissing("native_predicate_unknown:" + name)
        return result.value

    def visible_labels(self, labels, view="any", readable=False):
        out = []
        for label in labels:
            value = self.visibility(label, view, "readable" if readable else "visible")
            if value is None:
                raise SceneFactMissing(
                    "current_visual_evidence_missing", labels=[label]
                )
            if value:
                out.append(label)
        return out
