"""Live ID24 initial truth adapter; never use the source demonstration as gold.

Implements SnapshotOracle's build/report interface. All measurement and visual
qualification still use the existing reset capture. The only source verifier
change is a per-case frozen source hash in place of the legacy task registry.
"""

from __future__ import annotations

import copy
import math
import time
from collections import Counter
from pathlib import Path

from ..initial_eligibility import qualify_initial_item
from ..initial_scene import SceneFactMissing, SceneFacts, bound_file
from ..initial_truth import ITEM_FIELDS, _dependencies, compiler_bindings
from ..oracle import InitialTruthInvalid
from ..qualification import (
    QualificationStore, fullsnapshot_binding, initial_review_content_binding,
    initial_review_template, validate_initial_review,
)
from ..storage import file_sha, fingerprint, read_json, write_new, case_digest, table_digest, portable_fingerprint
from .instructions import model_instruction
from .asset_geometry import (
    OOD_PATH as OOD_ASSET_PATH, PATH as ASSET_PATH, bind_snapshot_assets, build_asset_context,
    registry_path as asset_registry_path,
    compile_case_geometry, validate_registry_path,
)
from .questions import (
    BANK_PATH, QuestionBindingError, _objects, build_questions,
    compile_measured_reference,
)
from .missing_dependencies import missing_requirements
from .case_calibration import (PATH as CALIBRATION_PATH, apply_case_calibration, calibrated_visibility,
                               table_path as calibration_table_path)
from .case_calibration import PATH as CASE_CALIBRATION_ID_PATH


def _compiler_key(path):
    """Package-relative name of a compiler input; data-package tables keep their historical ``data/<name>``."""
    from ..datapaths import contracts_dir

    path = Path(path)
    try:
        return str(path.relative_to(Path(__file__).parents[1]))
    except ValueError:
        return "data/" + path.relative_to(contracts_dir()).as_posix()


def _asset_table(case):
    """ID24 keeps the module-level table (patched by compiler-upgrade tests)."""
    path = asset_registry_path(case)
    return path if path == OOD_ASSET_PATH or path.name.endswith("v3-classify.json") else ASSET_PATH


def _calibration_table(case):
    """ID24 keeps the module-level table; an OOD24 case uses its wave table."""
    path = calibration_table_path(case)
    return CALIBRATION_PATH if path == CASE_CALIBRATION_ID_PATH else path
from .metric_contract import PATH as METRIC_PATH, metric_receipt


class ID24SceneFacts(SceneFacts):
    """Measured scene with exact ID24 source/instruction/asset bindings."""

    def __init__(self, snapshot, assets, case_record):
        self.case_record = copy.deepcopy(case_record)
        receipt = model_instruction(case_record)
        if (snapshot.task_name != case_record["task_name"]
            or snapshot.layout_id != case_record["layout_id"]
            or snapshot.public.get("instruction") != receipt["text"]
            or snapshot.provenance.get("id24_case_contract_sha256") != case_digest(case_record)
            or snapshot.provenance.get("id24_case_id") != case_record["case_id"]):
            raise SceneFactMissing("id24_snapshot_case_or_instruction_mismatch")
        if (snapshot.provenance.get("simulator_initialized") is not True
            or snapshot.provenance.get("mode") != "live_simulator"):
            raise SceneFactMissing("id24_actual_native_reset_required")
        super().__init__(snapshot, assets)
        instruction_path = self.root / "private/instruction_normalization.json"
        captured = read_json(instruction_path) if instruction_path.is_file() else {}
        if (captured.get("episode_id") != snapshot.episode_id
            or any(captured.get(k) != receipt[k] for k in (
                "case_contract_sha256", "policy_sha256", "text", "original_text",
                "original_instruction_sha256", "model_instruction_sha256", "rule", "changed"))):
            raise SceneFactMissing("id24_instruction_receipt_unbound")
        for label, config in _objects(case_record).items():
            if label not in self.objects:
                continue  # Individual recipes require their complete inventory.
            asset = config.get("asset", "").split("/")
            category = config.get("category", asset[-2] if len(asset) >= 3 else None)
            index = config.get("category_idx", int(asset[-1]) if len(asset) >= 3 and asset[-1].isdigit() else None)
            if (category is not None and self.objects[label]["category"] != category
                or index is not None and self.objects[label]["category_idx"] != index):
                raise SceneFactMissing("id24_reset_asset_identity_changed", labels=[label])
        self.id24_binding = {
            "case_contract_sha256": case_digest(case_record),
            "native_step_id": 0,
            "source_task_sha256": case_record["runtime"]["task_source"]["sha256"],
            "image_sha256": [row["sha256"] for row in snapshot.public["images"]],
        }
        # Optional scene-owner *measured* facts. Static source task_state is not
        # admitted through this channel; a frame-0 readback receipt is required.
        readback = self.task_state.get("id24_initial_readback", {})
        if readback:
            if (readback.get("source") != "measured_reset_readback"
                or readback.get("native_step_id") != 0
                or readback.get("episode_id") != snapshot.episode_id):
                raise SceneFactMissing("id24_initial_readback_unbound")
            for label, traits in readback.get("traits", {}).items():
                obj = self.require(label)
                if not isinstance(traits, dict):
                    raise SceneFactMissing("id24_initial_readback_traits_invalid")
                # State-dependent colors/opening/folding facts override no mesh
                # semantics; source asset shape and category remain immutable.
                if set(traits) - {"color", "opening_state", "folding_state", "handle_visible"}:
                    raise SceneFactMissing("id24_initial_readback_trait_not_allowed")
                obj["semantic"].update(copy.deepcopy(traits))
                obj["verified_semantic_traits"] = sorted(set(obj.get("verified_semantic_traits", [])) | set(traits))
            if "conveyor_candidate_labels" in readback:
                labels = readback["conveyor_candidate_labels"]
                if not isinstance(labels, list) or len(labels) != len(set(labels)) or not set(labels) <= set(self.objects):
                    raise SceneFactMissing("id24_live_conveyor_inventory_invalid")
                self.id24_binding["conveyor_candidate_labels"] = labels
            if readback.get("mirror_axis_long_board_verified") is True:
                self.id24_binding["mirror_axis_long_board_verified"] = True
        self.provenance.update(
            instruction_normalization_sha256=file_sha(instruction_path),
            instruction_normalization_policy_sha256=receipt["policy_sha256"],
            scene_facts_sha256=fingerprint(self.objects),
        )

    def _expected_task_source(self, key):
        """sha256 the task module must have: pinned in the case record, or (RoboQuiz scenes, which run the
        checkout's simulator) the digest source verification admitted for this episode."""
        pinned = (self.case_record.get("runtime") or {}).get("task_source")
        if pinned is not None:
            return pinned["sha256"]
        path = self.root / "private/id24_runtime_admission.json"
        if not path.is_file():
            raise SceneFactMissing("id24_runtime_admission_missing")
        expected = (read_json(path).get("simulator_sources") or {}).get(key)
        if not expected:
            raise SceneFactMissing("id24_native_task_source_receipt_invalid")
        return expected

    def _verify_source(self):
        path = self.root / "private/native_sources.json"
        if not path.is_file():
            raise SceneFactMissing("native_source_archive_missing")
        receipt = read_json(path)
        key = f"task/RoboDojo/tasks/{self.task_name}.py"
        descriptor = receipt.get("source_archive", {}).get(key)
        expected = self._expected_task_source(key)
        if (not descriptor or descriptor.get("sha256") != expected
            or receipt.get("python_source_sha256", {}).get(key) != expected):
            raise SceneFactMissing("id24_native_task_source_receipt_invalid")
        source = bound_file(self.root, descriptor)
        return {
            "task_source_sha256": file_sha(source),
            "native_source_receipt_sha256": file_sha(path),
            "snapshot_sha256": fullsnapshot_binding(self.snapshot),
            "measured_truth_sha256": fingerprint(self.snapshot.private),
            "source_path": key,
            "case_contract_sha256": case_digest(self.case_record),
        }

    def _apply_state_facts(self):
        # The legacy table includes claims such as all hanging handles visible
        # and all garments spread out. Those old-layout facts are not ID24 gold.
        if self.task_name in {"set_button_colors", "hold_button_until_cue"}:
            labels = ("left_button", "right_button") if self.task_name == "set_button_colors" else ("button",)
            for label in labels:
                obj = self.objects.get(label)
                if obj is not None:
                    # SpringButton's asset color can be recolored by the task
                    # state machine. Admit only live readback or bound review.
                    obj["semantic"].pop("color", None)
                    obj["verified_semantic_traits"] = [t for t in obj.get("verified_semantic_traits", []) if t != "color"]

    def machine_visibility(self, label, view="any", trait="visible"):
        # An instance mask identifies pixels belonging to a known asset. Its
        # area does not show that a digit/symbol can actually be read: the
        # first ID24 reset exposed 217 pixels of an occluded digit's bottom.
        # Keep the legacy heuristic unchanged; ID24 readability requires an
        # independent observation bound to these exact snapshot pixels.
        if getattr(self, "automatic_calibration", None) is not None:
            return calibrated_visibility(self, label, view, trait, super().machine_visibility)
        if trait == "readable":
            self.require(label)
            return None
        return super().machine_visibility(label, view, trait)

    def projected(self, label, view="cam_head"):
        obj = self.require(label)
        if obj["kind"] != "Articulation":
            return super().projected(label, view)
        # Authored laptop/button bounds do not describe their current joints.
        # For image-side/order questions use the same RGB's instance mask, not
        # the articulation root pose or a static bbox projected into the image.
        camera = self.visual.get("cameras", {}).get(view, {})
        row = camera.get("objects", {}).get(label, {})
        box = row.get("bbox_xyxy")
        if (camera.get("synchronization", {}).get("status") != "captured"
            or row.get("status") != "captured" or row.get("visible_pixel_count", 0) <= 0
            or not isinstance(box, list) or len(box) != 4
            or any(type(x) not in (int, float) or not math.isfinite(x) for x in box)
            or box[0] > box[2] or box[1] > box[3]):
            raise SceneFactMissing("id24_articulation_current_image_bounds_missing", labels=[label])
        self.queried_capabilities.add((label, view, "visible"))
        return [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]

    def conveyor_candidate_inventory(self):
        """Bind the full declared initial stream to current actors, not pixels.

        Conveyor's frozen view has no embedded layout. Only the LABELS of its
        initial_object_poses declare the inventory; their source coordinates
        are never used. Current layout, loaded assets and actual poses must
        independently cover that inventory before visibility may count it.
        """
        receipt = getattr(self, "snapshot_asset_binding", None) or {}
        facts = self.case_record.get("source_facts", {})
        declared = facts.get("initial_object_poses")
        if declared is None and isinstance(facts.get("conveyor_inventory"), dict):
            # RoboQuiz episodes without a manifest (V/B/REC) declare the stream in their layout.json.
            labels = facts["conveyor_inventory"].get("labels")
            declared = {label: None for label in labels} if isinstance(labels, list) else None
        if (self.task_name != "match_and_pick_from_conveyor"
            or receipt.get("files_verified") is not True
            or receipt.get("case_contract_sha256") != case_digest(self.case_record)
            or not isinstance(declared, dict) or not declared):
            raise SceneFactMissing("conveyor_initial_inventory_declaration_unbound")
        labels = sorted(declared)
        layout = _objects({"source_documents": {"layout.json": self.snapshot.private.get("layout", {})}})
        plane = "conveyor/conveyor/0"
        current = {label for label, obj in self.objects.items()
                   if obj["kind"] == "Rigid" and obj["instance_config"].get("relative_plane") == plane}
        loaded = {label for label, obj in layout.items()
                  if obj["kind"] == "Rigid" and obj.get("relative_plane") == plane}
        if current != set(labels) or loaded != set(labels):
            raise SceneFactMissing("conveyor_current_candidate_inventory_incomplete_or_extra")
        bound_objects = {}
        for label in labels:
            obj, config = self.objects[label], self.objects[label]["instance_config"]
            src, bound = layout[label], receipt.get("objects", {}).get(label, {})
            state = self.measured_truth.get("objects", {}).get(label, {})
            key = obj["kind"], obj["category"], obj["category_idx"]
            asset = self.assets_geometry.get(key, {})
            pose = state.get("pose")
            if (src.get("kind") != key[0] or src.get("category") != key[1]
                or src.get("category_idx") != key[2] or src.get("scale", [1, 1, 1]) != obj["scale"]
                or config.get("label") != label or config.get("relative_plane") != plane
                or config.get("scale", [1, 1, 1]) != obj["scale"]
                or bound.get("captured_metadata_sha256") != fingerprint(obj["metadata"])
                or bound.get("captured_config_sha256") != fingerprint(config)
                or not asset.get("asset_sha256") or bound.get("asset_sha256") != asset["asset_sha256"]
                or not asset.get("metadata_sha256") or bound.get("metadata_sha256") != asset["metadata_sha256"]
                or state.get("exists") is not True or pose != obj["pose"]
                or not isinstance(pose, list) or len(pose) != 7
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in pose)):
                raise SceneFactMissing("conveyor_current_candidate_binding_invalid:" + label)
            bound_objects[label] = dict(asset_sha256=bound["asset_sha256"], metadata_sha256=bound["metadata_sha256"],
                captured_config_sha256=fingerprint(config), current_pose_sha256=fingerprint(pose), relative_plane=plane)
        explicit = self.id24_binding.get("conveyor_candidate_labels")
        if explicit is not None and set(explicit) != set(labels):
            raise SceneFactMissing("conveyor_readback_inventory_conflicts_with_current_actors")
        return labels, {"schema": "agentbench.id24.conveyor-current-inventory.v1",
            "case_id": self.case_record["case_id"], "case_contract_sha256": case_digest(self.case_record),
            "declaration_source": "frozen source_facts.initial_object_poses keys only",
            "declared_labels": labels, "snapshot_sha256": fullsnapshot_binding(self.snapshot),
            "snapshot_asset_binding_sha256": fingerprint(receipt), "current_layout_sha256": fingerprint(self.snapshot.private["layout"]),
            "objects": bound_objects, "source_coordinates_used": False, "future_trajectory_read": False}

    def mirror_axis_geometry(self):
        """Identify the task's long board without changing verified mesh kind.

        Roles select current actors; lengths come from their SHA-bound authored
        rigid geometry and captured scale. No target position or demonstration
        state participates. Visibility remains a separate same-image dependency.
        """
        receipt = getattr(self, "snapshot_asset_binding", None) or {}
        if (self.task_name != "mirror_pair_layout" or receipt.get("files_verified") is not True
            or receipt.get("case_contract_sha256") != case_digest(self.case_record)):
            raise SceneFactMissing("mirror_axis_current_assets_unbound", labels=["axis"])
        roles = _objects(self.case_record)
        # One block and one short board per side in ID/V/S; the behavior variants drop a pair or add
        # pieces (``reference_block_2``, ``loose_short_2``), so the pieces are the case's declared ones.
        pieces = sorted(label for label in roles if label.startswith(("reference_", "loose_")))
        labels = ["axis"] + pieces
        expected_roles = {"axis": "reference", **{label: "reference" if label.startswith("reference_") else "movable"
                                                  for label in pieces}}
        short_boards = [label for label in pieces if label.split("_")[1] == "short"]
        measurements = {}
        for label in labels:
            obj, source = self.require(label), roles.get(label, {})
            key = (obj["kind"], obj["category"], obj["category_idx"])
            bound = receipt.get("objects", {}).get(label, {})
            asset = self.assets_geometry.get(key, {})
            if (obj["kind"] != "Rigid" or source.get("role") != expected_roles[label]
                or source.get("asset") != f"{key[0]}/{key[1]}/{key[2]:05d}"
                or bound.get("captured_metadata_sha256") != fingerprint(obj["metadata"])
                or bound.get("captured_config_sha256") != fingerprint(obj["instance_config"])
                or not asset.get("metadata_sha256")
                or bound.get("metadata_sha256") != asset["metadata_sha256"]
                or bound.get("asset_sha256") != asset.get("asset_sha256")):
                raise SceneFactMissing("mirror_axis_current_geometry_unbound", labels=[label])
            scale = obj["scale"]
            if (not isinstance(scale, list) or len(scale) != 3
                or scale != obj["instance_config"].get("scale", [1, 1, 1])
                or any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0 for x in scale)):
                raise SceneFactMissing("mirror_axis_current_scale_invalid", labels=[label])
            extents = [(hi - lo) * factor for lo, hi, factor in zip(
                asset["local_bbox_min"], asset["local_bbox_max"], scale)]
            if len(extents) != 3 or any(not math.isfinite(x) or x <= 0 for x in extents):
                raise SceneFactMissing("mirror_axis_current_bounds_invalid", labels=[label])
            dims = sorted(extents, reverse=True)
            measurements[label] = {"asset_sha256": bound["asset_sha256"],
                "metadata_sha256": bound["metadata_sha256"], "scale": copy.deepcopy(scale),
                "scaled_local_extents_m": extents, "longest_extent_m": dims[0],
                "length_width_ratio": dims[0] / dims[1], "owner_role": source["role"]}
        axis = measurements["axis"]
        if (self.trait("axis", "kind") != "board"
            or "kind" not in self.require("axis").get("verified_semantic_traits", [])
            or any(axis["longest_extent_m"] <= measurements[x]["longest_extent_m"] + 1e-9 for x in labels[1:])
            or any(axis["length_width_ratio"] <= measurements[x]["length_width_ratio"] + 1e-9
                   for x in short_boards)):
            raise SceneFactMissing("mirror_axis_long_board_not_unique", labels=["axis"])
        return {"schema": "agentbench.id24.mirror-axis-geometry.v1", "case_id": self.case_record["case_id"],
            "case_contract_sha256": case_digest(self.case_record), "snapshot_sha256": fullsnapshot_binding(self.snapshot),
            "snapshot_asset_binding_sha256": fingerprint(receipt), "axis_label": "axis",
            "semantic_kind_unchanged": "board", "measurements": measurements,
            "checks": {"unique_longest_task_object": True, "more_elongated_than_every_short_board": True}}


    def mug_color_pair(self):
        """Select from the frozen public palette after checking all mug colors.

        The new layouts also contain a black mug. It needs a proven color,
        remains in the inventory, and cannot be named by this old template.
        Unknown colors are never silently discarded.
        """
        from itertools import combinations
        from ..initial_perception import _perception_rules, MUG_RELATION_QUESTION_ID
        if self.task_name != "hang_mugs":
            raise SceneFactMissing("id24_mug_palette_task_mismatch")
        rule = _perception_rules()["questions"][MUG_RELATION_QUESTION_ID]["runtime_parameters"]
        labels = self.labels(category="mug")
        colors = {label: self.trait(label, "color") for label in labels}
        for label, color in colors.items():
            if not isinstance(color, str) or color not in {*rule["known_colors"], "black"}:
                raise SceneFactMissing("id24_mug_palette_unknown_color", labels=[label])
        counts, candidates = Counter(colors.values()), []
        for label, color in colors.items():
            if (color not in rule["known_colors"] or counts[color] != 1
                or set(rule.get("confusable_colors", {}).get(color, [])) & set(counts)
                or any(self.machine_visibility(label, "cam_head", trait) is not True for trait in ("visible", "color"))):
                continue
            candidates.append((color, label, self.projected(label)[0]))
        for a, b in combinations(sorted(candidates), 2):
            if abs(a[2] - b[2]) > 2.0:
                pair = ((a[1], a[0]), (b[1], b[0]))
                return pair, {"schema": "agentbench.id24.mug-color-pair.v1",
                    "snapshot_sha256": fullsnapshot_binding(self.snapshot), "case_contract_sha256": case_digest(self.case_record),
                    "complete_current_color_inventory": colors, "selected_labels": [a[1], b[1]],
                    "excluded_palette_labels": [label for label, color in colors.items() if color not in rule["known_colors"]],
                    "selection": "unique_nonconfusable_supported_colors_sorted_by_descriptor_then_distinct_head_x"}
        raise SceneFactMissing("no_unique_head_visible_mug_color_pair", labels=labels)


class ID24SnapshotOracle:
    """Runner-compatible zero-model compiler for all frozen ID24 cases.

    ``manifest`` is the already verified frozen manifest, ``assets`` is the
    frozen ID24 asset registry path. An in-memory geometry list is supported
    only for injected CPU scene fixtures. ``build`` does not invoke a
    provider or advance physics. Callers must persist last_report and reject
    dispatch when its dispatch_ready is false.
    """

    def __init__(self, manifest, assets, qualification_root=None, *, question_ids=None,
                 wait_seconds=0, clock=None, sleep=None, automatic=False):
        cases = manifest["cases"] if isinstance(manifest, dict) else manifest
        self.cases = {(c["task_name"], c["layout_id"]): copy.deepcopy(c) for c in cases}
        if len(self.cases) != len(cases):
            raise ValueError("id24_oracle_duplicate_case")
        self.asset_registry_path = Path(assets) if isinstance(assets, (str, Path)) else None
        if self.asset_registry_path is not None:
            validate_registry_path(self.asset_registry_path)
        self.assets = None if self.asset_registry_path is not None else copy.deepcopy(assets)
        self.question_ids = frozenset(question_ids) if question_ids is not None else None
        if question_ids is not None and (not self.question_ids or len(self.question_ids) != len(question_ids)):
            raise ValueError("id24_oracle_question_selection_invalid")
        if type(automatic) is not bool:
            raise ValueError("id24_automatic_mode_must_be_boolean")
        if automatic and wait_seconds:
            raise ValueError("id24_automatic_mode_does_not_wait_for_human_review")
        self.automatic = automatic
        self.qualification_root = qualification_root
        if (type(wait_seconds) not in (int, float) or not math.isfinite(wait_seconds)
            or wait_seconds < 0 or wait_seconds and qualification_root is None):
            raise ValueError("ID24 visual review wait requires a store and a finite nonnegative duration")
        self.wait_seconds = float(wait_seconds)
        self._clock, self._sleep = clock or time.monotonic, sleep or time.sleep
        self.heartbeat = None
        self.last_report = self.last_visual_review = None
        self._last_snapshot_sha256 = None

    def build(self, snapshot, *, qualification=None):
        if self.automatic and qualification is not None:
            raise InitialTruthInvalid("id24_automatic_mode_does_not_accept_current_human_review")
        questions, items = self._build(snapshot, qualification=qualification)
        if self.last_report["dispatch_ready"] or not self.wait_seconds or qualification is not None:
            return questions, items
        # Review is tied to this live reset, including its episode identity.
        # Keep the simulator alive while waiting; never reset or ask a model.
        template = self.qualification_template(snapshot, items)
        store = QualificationStore(self.qualification_root)
        path = store.path(snapshot.task_name, snapshot.layout_id, template["content_sha256"])
        request = dict(qualification=template, output_path=str(path),
                       review_before_candidate_answers=True, model_calls=0)
        request_path = snapshot.public_root.parent / "private/qualification_request.json"
        if request_path.exists():
            if read_json(request_path) != request:
                raise InitialTruthInvalid("ID24 current-reset visual review request changed")
        else:
            write_new(request_path, request)
        deadline = self._clock() + self.wait_seconds
        heartbeat_at = self._clock()
        last_review_sha = fingerprint(self.last_visual_review)
        while self._clock() < deadline:
            if self.heartbeat and self._clock() >= heartbeat_at:
                self.heartbeat()
                heartbeat_at = self._clock() + 30
            review = store.load_exact(snapshot.task_name, snapshot.layout_id, template["content_sha256"])
            review_sha = fingerprint(review)
            if review is not None and review_sha != last_review_sha:
                questions, items = self._build(snapshot, qualification=review)
                last_review_sha = review_sha
                if self.last_report["dispatch_ready"]:
                    return questions, items
            remaining = deadline - self._clock()
            if remaining > 0:
                self._sleep(min(.25, remaining))
        # The episode-level gate turns pending truth into an infra error before
        # the first paid question. A timeout never becomes a zero model score.
        return questions, items

    def _build(self, snapshot, *, qualification=None):
        case = self.cases.get((snapshot.task_name, snapshot.layout_id))
        if case is None:
            raise InitialTruthInvalid("id24_oracle_case_outside_manifest")
        try:
            compiled_assets = compile_case_geometry(case, verify_files=True) if self.asset_registry_path is not None else None
            assets = compiled_assets["assets"] if compiled_assets else self.assets
            scene = ID24SceneFacts(snapshot, assets, case)
            snapshot_assets = bind_snapshot_assets(case, scene.frame["object_metadata"], verified_receipt=compiled_assets["receipt"]) if compiled_assets else None
            if snapshot_assets:
                scene.snapshot_asset_binding = snapshot_assets
        except (SceneFactMissing, OSError, KeyError, ValueError) as error:
            raise InitialTruthInvalid("ID24 current reset/source rejected: " + str(error)) from error
        try:
            automatic = apply_case_calibration(scene, case) if self.automatic else None
        except (SceneFactMissing, OSError, KeyError, ValueError) as error:
            raise InitialTruthInvalid("ID24 automatic calibration rejected: " + str(error)) from error
        metrics = metric_receipt(snapshot.task_name) if self.automatic else None
        initial = build_questions(case)
        headers = [{k: copy.deepcopy(v) for k, v in item.items() if k in ITEM_FIELDS} for item in initial["private_items"]]
        if self.question_ids is not None:
            if not self.question_ids <= {h["question_id"] for h in headers}:
                raise InitialTruthInvalid("id24_oracle_unknown_selected_question")
            headers = [h for h in headers if h["question_id"] in self.question_ids]
        selected_ids = {h["question_id"] for h in headers}
        public = [q for q in initial["public_questions"] if q["question_id"] in selected_ids]
        bindings = compiler_bindings(scene, headers, public)
        own_files = [Path(__file__), Path(__file__).with_name("questions.py"), Path(__file__).with_name("instructions.py"), Path(__file__).with_name("asset_geometry.py"), Path(__file__).with_name("plan_equivalence.py"), _asset_table(case), BANK_PATH, BANK_PATH.with_name("id24.instruction-normalization.v1.json"), BANK_PATH.with_name("id24.plan-equivalences.v1.json")]
        if case.get("ood24") is not None:
            own_files += [Path(__file__).with_name("ood_vqa.py"), BANK_PATH.with_name("ood24.vqa-variants.v1.json")]
        bindings["id24_compiler_files"] = {_compiler_key(p): file_sha(p) for p in own_files}
        for path in (Path(__file__).with_name("word_equivalence.py"), Path(__file__).with_name("question_revision.py"), Path(__file__).with_name("missing_dependencies.py"), BANK_PATH.with_name("id24.word-equivalences.v1.json")):
            bindings["id24_compiler_files"][_compiler_key(path)] = file_sha(path)
        if automatic:
            for path in (Path(__file__).with_name("case_calibration.py"), _calibration_table(case),
                         Path(__file__).with_name("metric_contract.py"), METRIC_PATH):
                bindings["id24_compiler_files"][_compiler_key(path)] = file_sha(path)
            bindings["id24_metric_contract_sha256"] = fingerprint(metrics)
        bindings["id24_compiler_sha256"] = fingerprint(bindings["id24_compiler_files"])
        bindings["asset_geometry_sha256"] = fingerprint(assets)
        if compiled_assets:
            bindings["id24_asset_registry_sha256"] = table_digest(_asset_table(case))
            bindings["id24_case_assets_sha256"] = portable_fingerprint(compiled_assets["receipt"])
            bindings["id24_snapshot_assets_sha256"] = fingerprint(snapshot_assets)
        bindings["case_contract_sha256"] = case_digest(case)
        self.last_visual_review = None
        if not self.automatic and qualification is None and self.qualification_root:
            digest = initial_review_content_binding(snapshot, headers, bindings=bindings)
            qualification = QualificationStore(self.qualification_root).load_exact(snapshot.task_name, snapshot.layout_id, digest)
        if qualification is not None:
            qualification = validate_initial_review(qualification, snapshot, headers, bindings=bindings)
            scene.apply_review(qualification, items=headers, bindings=bindings)
            self.last_visual_review = copy.deepcopy(qualification)
        reset = {
            "schema": "agentbench.id24.reset-facts.v1", "case_id": case["case_id"],
            "case_contract_sha256": case_digest(case), "episode_id": snapshot.episode_id,
            "native_step_id": 0, "reset_sha256": fullsnapshot_binding(snapshot),
            "image_sha256": [r["sha256"] for r in snapshot.public["images"]], "questions": {},
        }
        generated_by_id, errors, proofs = {}, {}, {}
        for header in headers:
            qid = header["question_id"]
            scene.queried_traits.clear()
            scene.queried_capabilities.clear()
            generated = {"reference": None, "required_object_labels": [], "exempt_object_labels": [], "requirements": {}}
            try:
                generated = compile_measured_reference(case, scene, qid)
                if not isinstance(generated.get("reference"), dict):
                    raise SceneFactMissing("id24_measured_reference_missing")
            except SceneFactMissing as missing:
                errors[qid] = {"reason": missing.reason, "labels": missing.labels}
                generated["required_object_labels"] = list(missing.labels)
                generated["requirements"] = missing_requirements(scene, header, missing,
                    public_question=next(q for q in public if q["question_id"] == qid))
            generated["requirements"] = _dependencies(scene, generated["requirements"], generated.get("exempt_object_labels", []))
            # Some legacy plan selectors copy asset digit/symbol fields
            # directly without scene.trait(). Make those hidden dependencies
            # explicit in ID24, including complete arrangement plans.
            readable = generated["requirements"].setdefault("readable", [])
            for row in generated["requirements"].get("semantic", []):
                if row.get("trait") in {"digit", "symbol"}:
                    need = {"label": row["label"], "view": row.get("view", "any")}
                    if need not in readable:
                        readable.append(need)
            for obj in (generated.get("reference") or {}).get("canonical_plan", {}).get("inventory", []):
                if {"digit", "symbol"}.intersection(obj.get("selector", {})):
                    label = obj.get("id")
                    if label not in scene.objects:
                        raise InitialTruthInvalid("id24_plan_numeric_selector_missing_current_instance")
                    need = {"label": label, "view": "any"}
                    if need not in readable:
                        readable.append(need)
            verdict = qualify_initial_item(scene, qid, generated["requirements"], visual_review=qualification)
            status = verdict["eligibility"]
            if status.get("reason", "").startswith("auto_eligibility_unknown:"):
                status = {"status": "pending", "reason": status["reason"]}
            if qid in errors and status["status"] != "ineligible":
                status = {"status": "pending", "reason": "id24_current_truth_unavailable:" + errors[qid]["reason"]}
            if automatic:
                verdict["proof"]["automatic_calibration_sha256"] = fingerprint(automatic)
                verdict["proof"]["metric_contract_sha256"] = fingerprint(metrics)
                verdict["proof"]["method"] = "frozen_case_calibration_and_current_measurements"
                if qid in automatic["excluded_questions"]:
                    status = {"status": "ineligible", "reason": automatic["excluded_questions"][qid]}
                    verdict["proof"]["method"] = "frozen_case_calibration_exclusion"
            proofs[qid] = verdict["proof"]
            generated_by_id[qid] = generated
            observed = {"reference": generated.get("reference"), "eligibility": status, "evidence_sha256": fingerprint({"generated": generated, "proof": verdict["proof"], "bindings": bindings})}
            if "public_runtime_fields" in generated:
                observed["public_runtime_fields"] = generated["public_runtime_fields"]
            reset["questions"][qid] = observed
            if self.heartbeat:
                self.heartbeat()
        bundle = build_questions(case, reset)
        items = [i for i in bundle["private_items"] if i["question_id"] in selected_ids]
        questions = [q for q in bundle["public_questions"] if q["question_id"] in selected_ids]
        for item, question in zip(items, questions):
            qid = item["question_id"]
            generated = generated_by_id[qid]
            for key in ("required_object_labels", "exempt_object_labels", "requirements"):
                item[key] = copy.deepcopy(generated.get(key, [] if key.endswith("labels") else {}))
            item["eligibility_proof"] = proofs[qid]
            if qid in errors:
                item["truth_error"] = errors[qid]
            item.setdefault("structured_reference", None)
            item["initial_truth_provenance"] = {
                "mode": "runtime", "status": item["truth_status"],
                "snapshot_sha256": fullsnapshot_binding(snapshot), "bindings_sha256": fingerprint(bindings),
                "reference_sha256": fingerprint(item["reference"]),
                "structured_reference_sha256": fingerprint(item["structured_reference"]),
                "generator": copy.deepcopy(item["provenance"]),
            }
            if automatic:
                item["initial_truth_provenance"]["automatic_calibration_sha256"] = fingerprint(automatic)
                item["initial_truth_provenance"]["metric_contract_sha256"] = fingerprint(metrics)
            if "measurement_proof" in generated:
                item["initial_truth_provenance"]["measurement_proof"] = copy.deepcopy(generated["measurement_proof"])
            if snapshot_assets:
                item["initial_truth_provenance"]["id24_asset_context"] = build_asset_context(case, snapshot_assets,
                    snapshot_sha256=fullsnapshot_binding(snapshot), bindings_sha256=fingerprint(bindings))
            for key in ("answer_protocol_version", "answer_protocol_sha256", "answer_schema", "answer_schema_id"):
                item[key] = copy.deepcopy(question[key])
            question["images"] = copy.deepcopy(snapshot.public["images"])
            if question.get("input_kind") == "images_and_public_calibration":
                question["public_measurements"] = copy.deepcopy(snapshot.public["measurements"])
        self._last_snapshot_sha256 = fullsnapshot_binding(snapshot)
        self.last_report = {
            "schema": "agentbench.id24.initial-truth.v1", "episode_id": snapshot.episode_id,
            "case_id": case["case_id"], "task_name": snapshot.task_name, "layout_id": snapshot.layout_id,
            "bindings": bindings, "counts": {"total": len(items), "eligibility": dict(Counter(i["eligibility"]["status"] for i in items))},
            "truth_errors": errors, "model_calls": 0,
            "instruction_receipt": bundle["private_instruction_receipt"],
            "asset_verification": compiled_assets["receipt"] if compiled_assets else None,
            "snapshot_asset_binding": snapshot_assets,
            "dispatch_ready": all(i["eligibility"]["status"] in {"eligible", "ineligible"} for i in items),
        }
        if automatic:
            self.last_report["automatic_calibration"] = automatic
            self.last_report["metrics_contract"] = metrics
        measurement_proofs = {qid: g["measurement_proof"] for qid, g in generated_by_id.items() if "measurement_proof" in g}
        if measurement_proofs:
            self.last_report["measurement_proofs"] = copy.deepcopy(measurement_proofs)
        return questions, items

    def qualification_template(self, snapshot, items):
        if self._last_snapshot_sha256 != fullsnapshot_binding(snapshot):
            _, items = self.build(snapshot)
        return initial_review_template(snapshot, items, bindings=self.last_report["bindings"])

    def qualification_path(self, snapshot):
        if self.qualification_root is None:
            raise ValueError("Qualification store root is not configured")
        if self._last_snapshot_sha256 != fullsnapshot_binding(snapshot):
            _, items = self.build(snapshot)
        else:
            case = self.cases[(snapshot.task_name, snapshot.layout_id)]
            items = build_questions(case)["private_items"]
            if self.question_ids is not None:
                items = [i for i in items if i["question_id"] in self.question_ids]
        digest = initial_review_content_binding(snapshot, items, bindings=self.last_report["bindings"])
        return QualificationStore(self.qualification_root).path(snapshot.task_name, snapshot.layout_id, digest)
