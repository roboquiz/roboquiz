"""Bind question contracts to an immutable initialization snapshot.

Runtime truth is rebuilt from native reset facts, with independent observable
evidence bound to that snapshot and compiler. Explicit legacy mode preserves
historical contracts and their original qualification rules.
"""

from __future__ import annotations

import copy
import time
from pathlib import Path
from .compat import load, project_root
from .contracts import InitialSnapshot
from .geometry import actual_centers
from .qualification import (
    QualificationRequired,
    QualificationStore,
    fullsnapshot_binding,
    qualification_content_binding,
    qualification_source,
    qualification_template,
    validate_qualification,
    initial_review_content_binding,
    initial_review_template,
    validate_initial_review,
)
from .storage import file_sha, fingerprint, read_json, write_new


class InitialTruthInvalid(ValueError):
    category = "initial_truth_invalid"


class SnapshotOracle:
    def __init__(
        self,
        reference_root: Path,
        qualification_root: Path | None = None,
        *,
        qualification_wait_seconds=0,
        question_ids=None,
        truth_mode="runtime",
    ):
        self.root = Path(reference_root)
        if truth_mode not in {"runtime", "legacy"}:
            raise ValueError("Explicit initial truth_mode must be runtime or legacy")
        self.truth_mode = truth_mode
        self.last_report = None
        self.last_visual_review = None
        self._last_snapshot_sha256 = None
        self.pack = read_json(self.root / "pack.json")
        for row in self.pack["files"]:
            if file_sha(self.root / row["path"]) != row["sha256"]:
                raise ValueError("Reference pack changed")
        implementation_root = project_root().resolve()
        declared = set()
        for row in (
            self.pack.get("implementation_files", []) if truth_mode == "legacy" else []
        ):
            relative = Path(row["path"])
            allowed = (
                len(relative.parts) == 3
                and relative.parts[:2] == ("src", "agentbench")
                and relative.name.startswith("structured_")
                and relative.suffix == ".py"
            ) or relative == Path("scripts/build_structured_reference.py")
            path = implementation_root / relative
            if (
                relative.is_absolute()
                or ".." in relative.parts
                or not allowed
                or str(relative) in declared
            ):
                raise ValueError(
                    "Reference implementation path is outside the approved scope"
                )
            declared.add(str(relative))
            if any(
                (implementation_root / Path(*relative.parts[:index])).is_symlink()
                for index in range(1, len(relative.parts) + 1)
            ):
                raise ValueError("Reference implementation cannot use symlinks")
            if (
                not path.resolve().is_relative_to(implementation_root)
                or not path.is_file()
                or file_sha(path) != row["sha256"]
            ):
                raise ValueError("Reference compiler/scorer implementation changed")
        self.manifest = read_json(self.root / "grading_manifest.json")
        public_items = read_json(self.root / "inputs.json")["items"]
        if (
            "answer_protocol_version" in self.pack
            or "answer_protocol_sha256" in self.pack
        ):
            if not self.pack.get("answer_protocol_version") or not self.pack.get(
                "answer_protocol_sha256"
            ):
                raise ValueError("Reference pack answer protocol header is incomplete")
            for question in public_items:
                if any(
                    question.get(key) != self.pack[key]
                    for key in ("answer_protocol_version", "answer_protocol_sha256")
                ):
                    raise ValueError(
                        "Public question answer protocol differs from the reference pack"
                    )
        self.public = {q["instance_id"]: q for q in public_items}
        from .geometry import asset_geometry_sha256, load_asset_geometry

        self.assets = load_asset_geometry(self.root / "asset_geometry.json")
        self.pack_sha256 = file_sha(self.root / "pack.json")
        self.asset_geometry_sha256 = asset_geometry_sha256(
            self.root / "asset_geometry.json"
        )
        self.qualification_root = qualification_root
        self.qualification_wait_seconds = qualification_wait_seconds
        self.heartbeat = None
        self.question_ids = (
            frozenset(question_ids) if question_ids is not None else None
        )
        if question_ids is not None and (
            not self.question_ids or len(self.question_ids) != len(question_ids)
        ):
            raise ValueError("Explicit smoke question selection is empty or repeated")
        if qualification_wait_seconds and not qualification_root:
            raise ValueError(
                "Pre-answer qualification wait needs an explicit output root"
            )

    def _base(self, snapshot):
        rows = [
            q
            for q in self.manifest["items"]
            if (q["task_name"], q["layout_id"])
            == (snapshot.task_name, snapshot.layout_id)
        ]
        if rows:
            return rows
        from .catalog import is_robodojo_eval_id

        if not is_robodojo_eval_id(snapshot.layout_id):
            return rows
        return self._task_contracts(snapshot.task_name, snapshot.layout_id)

    def _task_contracts(self, task, layout_id):
        """Question contracts for a RoboDojo eval scene, taken from the task's template.

        The pack stores identical contracts and public records for every layout
        of a task (only instance/layout IDs and old evidence differ). A new
        scene gets those generic fields only: no old reference, annotation or
        image, so its truth is always compiled from the live scene.
        """
        from .initial_fixed_fallback import CONTRACT_FIELDS

        cache = self.__dict__.setdefault("_task_contract_cache", {})
        if (task, layout_id) in cache:
            return cache[(task, layout_id)]
        template = [q for q in self.manifest["items"] if q["task_name"] == task]
        if not template:
            return []
        first = min(q["layout_id"] for q in template)
        rows = []
        for source in sorted(
            (q for q in template if q["layout_id"] == first),
            key=lambda q: q["question_id"],
        ):
            instance = f"{task}/{layout_id}/{source['question_id']}"
            row = {k: copy.deepcopy(source[k]) for k in CONTRACT_FIELDS if k in source}
            row.update(instance_id=instance, layout_id=layout_id)
            public = {
                k: copy.deepcopy(v)
                for k, v in self.public[source["instance_id"]].items()
                if k not in ("images", "public_instruction_en")
            }
            public.update(instance_id=instance, layout_id=layout_id)
            if "public_instruction_en" in self.public[source["instance_id"]]:
                public["public_instruction_en"] = ""
            self.public[instance] = public
            rows.append(row)
        cache[(task, layout_id)] = rows
        return rows

    def _pins(self, snapshot):
        base = self._base(snapshot)
        return dict(
            reference_pack_sha256=self.pack_sha256,
            asset_geometry_sha256=self.asset_geometry_sha256,
            # Frozen source contracts only: runtime XYZ never changes this pin.
            question_contract_sha256=fingerprint(
                dict(
                    private=sorted(base, key=lambda row: row["question_id"]),
                    public=sorted(
                        [self.public[row["instance_id"]] for row in base],
                        key=lambda row: row["question_id"],
                    ),
                )
            ),
        )

    def qualification_template(self, snapshot, items):
        if self.truth_mode == "runtime":
            if self._last_snapshot_sha256 != fullsnapshot_binding(snapshot) or any(
                item.get("initial_truth_provenance", {}).get("bindings_sha256")
                != fingerprint(self.last_report["bindings"])
                for item in items
            ):
                _, items = self.build(snapshot)
            return initial_review_template(
                snapshot, items, bindings=self.last_report["bindings"]
            )
        return qualification_template(snapshot, items, **self._pins(snapshot))

    def qualification_path(self, snapshot):
        if not self.qualification_root:
            raise ValueError("Qualification store root is not configured")
        if self.truth_mode == "runtime":
            if self._last_snapshot_sha256 != fullsnapshot_binding(snapshot):
                self.build(snapshot)
            base = self._requested_base(snapshot)
            digest = initial_review_content_binding(
                snapshot, base, bindings=self.last_report["bindings"]
            )
        else:
            digest = qualification_content_binding(snapshot, **self._pins(snapshot))
        return QualificationStore(self.qualification_root).path(
            snapshot.task_name, snapshot.layout_id, digest
        )

    def build(self, snapshot: InitialSnapshot, *, qualification: dict | None = None):
        self.last_visual_review = None
        if self.truth_mode == "runtime":
            return self._build_runtime(snapshot, qualification=qualification)
        return self._build_legacy(snapshot, qualification=qualification)

    def _requested_base(self, snapshot):
        base = self._base(snapshot)
        if not base:
            raise ValueError("No approved question contracts for this case")
        if self.question_ids is not None:
            if not self.question_ids <= {row["question_id"] for row in base}:
                raise ValueError("Smoke question selection is absent from this task")
            base = [row for row in base if row["question_id"] in self.question_ids]
        return base

    def _build_runtime(self, snapshot, *, qualification=None):
        from .initial_truth import compile_initial_snapshot

        base = self._requested_base(snapshot)
        if (
            snapshot.provenance.get("simulator_initialized") is not True
            or snapshot.provenance.get("mode") != "live_simulator"
        ):
            raise InitialTruthInvalid(
                "Runtime truth requires native reset evidence; legacy/replay must explicitly select truth_mode=legacy"
            )
        # The approved pack is a contract/geometry source. No old answer,
        # visibility, selector or plan may reach the runtime truth compiler.
        headers = [
            {
                key: copy.deepcopy(value)
                for key, value in row.items()
                if key
                in {
                    "instance_id",
                    "task_name",
                    "layout_id",
                    "question_id",
                    "dimension",
                    "input_kind",
                    "question_en",
                    "aggregation_group",
                    "scoring_type",
                    "answer_protocol_sha256",
                    "answer_protocol_version",
                    "answer_schema",
                    "answer_schema_id",
                    "template_id",
                    "template_parameters",
                }
            }
            for row in base
        ]

        def compile_current(review=None):
            try:
                return compile_initial_snapshot(
                    snapshot,
                    headers,
                    self.public,
                    self.assets,
                    visual_review=review,
                    fallback_items=copy.deepcopy(base),
                )
            except (ValueError, KeyError) as error:
                raise InitialTruthInvalid(
                    "Dynamic compiler rejected current native source/evidence: "
                    + type(error).__name__
                ) from error

        questions, items, report = compile_current()
        if not isinstance(report, dict) or not isinstance(report.get("bindings"), dict):
            raise InitialTruthInvalid(
                "Dynamic compiler must return frozen source/implementation bindings"
            )
        bindings = copy.deepcopy(report["bindings"])
        self.last_report = copy.deepcopy(report)
        self._last_snapshot_sha256 = fullsnapshot_binding(snapshot)
        digest = initial_review_content_binding(snapshot, headers, bindings=bindings)

        def read_review(path):
            try:
                return read_json(path)
            except (ValueError, OSError) as error:
                raise InitialTruthInvalid(
                    "Current initial visual review file is invalid: "
                    + type(error).__name__
                ) from error

        path = None
        if self.qualification_root:
            path = QualificationStore(self.qualification_root).path(
                snapshot.task_name, snapshot.layout_id, digest
            )
            if qualification is None and path.exists():
                qualification = read_review(path)
        pending = any(
            item.get("eligibility", {}).get("status") == "pending" for item in items
        )
        if (
            qualification is None
            and pending
            and path is not None
            and self.qualification_wait_seconds
        ):
            request_path = (
                snapshot.public_root.parent / "private/qualification_request.json"
            )
            if not request_path.exists():
                write_new(
                    request_path,
                    dict(
                        qualification=initial_review_template(
                            snapshot, items, bindings=bindings
                        ),
                        output_path=str(path),
                        review_before_candidate_answers=True,
                    ),
                )
            deadline = time.monotonic() + self.qualification_wait_seconds
            last_heartbeat = 0
            while not path.exists():
                if time.monotonic() >= deadline:
                    raise QualificationRequired(
                        "Current initial visual evidence was not supplied before VQA"
                    )
                if self.heartbeat and time.monotonic() - last_heartbeat >= 30:
                    self.heartbeat()
                    last_heartbeat = time.monotonic()
                time.sleep(0.25)
            qualification = read_review(path)
        if qualification is not None:
            try:
                review = validate_initial_review(
                    qualification, snapshot, headers, bindings=bindings
                )
            except (ValueError, KeyError) as error:
                raise InitialTruthInvalid(
                    "Current initial visual review was rejected"
                ) from error
            questions, items, reviewed_report = compile_current(review)
            if reviewed_report.get("bindings") != bindings:
                raise InitialTruthInvalid(
                    "Initial source/compiler changed while awaiting independent evidence"
                )
            report = reviewed_report
            self.last_visual_review = copy.deepcopy(review)
        expected = {row["instance_id"] for row in base}
        if (
            len(items) != len(base)
            or len(questions) != len(base)
            or {row["instance_id"] for row in items} != expected
            or {row["instance_id"] for row in questions} != expected
        ):
            raise InitialTruthInvalid(
                "Dynamic compiler changed the permanent requested question scope"
            )
        for item in items:
            status = item.get("truth_status")
            if status not in {"verified", "unknown"}:
                raise InitialTruthInvalid("Dynamic initial truth status is missing")
            if item.get("eligibility", {}).get("status") == "eligible" and (
                status != "verified"
                or not isinstance(item.get("reference"), dict)
                or not isinstance(item.get("structured_reference"), dict)
            ):
                raise InitialTruthInvalid(
                    "Eligible initial item lacks current verified structured truth"
                )
            if status == "unknown":
                # The deterministic grader exits on pending/ineligible before
                # using a reference; this marker prevents a legacy judge route.
                item.setdefault("structured_reference", None)
            provenance = copy.deepcopy(item.get("initial_truth_provenance", {}))
            provenance.update(
                mode="runtime",
                status=status,
                snapshot_sha256=fullsnapshot_binding(snapshot),
                bindings_sha256=fingerprint(bindings),
                reference_sha256=fingerprint(item.get("reference")),
                structured_reference_sha256=fingerprint(
                    item.get("structured_reference")
                ),
            )
            item["initial_truth_provenance"] = provenance
        self.last_report = copy.deepcopy(report)
        self._last_snapshot_sha256 = fullsnapshot_binding(snapshot)
        return questions, items

    def _build_legacy(
        self, snapshot: InitialSnapshot, *, qualification: dict | None = None
    ):
        base = self._base(snapshot)
        if not base:
            raise ValueError("No approved question templates for this case")
        layout_hash = snapshot.provenance["layout_sha256"]
        if any(q["annotation_evidence"]["layout_sha256"] != layout_hash for q in base):
            raise ValueError("The ID layout differs from the approved task semantics")
        observed = {row["view"]: row["sha256"] for row in snapshot.public["images"]}
        exact_rgb = all(
            q["annotation_evidence"]["view_sha256"] == observed for q in base
        )
        reviewed_instruction_matches = all(
            "public_instruction_en" not in self.public[q["instance_id"]]
            or self.public[q["instance_id"]]["public_instruction_en"]
            == snapshot.public["instruction"]
            for q in base
        )
        needs_review = not (exact_rgb and reviewed_instruction_matches)
        binding = fullsnapshot_binding(snapshot)
        pins = self._pins(snapshot)
        content_binding = qualification_content_binding(snapshot, **pins)
        if qualification is None and self.qualification_root:
            store = QualificationStore(self.qualification_root)
            path = store.path(snapshot.task_name, snapshot.layout_id, content_binding)
            qualification = store.load_exact(
                snapshot.task_name, snapshot.layout_id, content_binding
            )
            legacy_path = (
                Path(self.qualification_root)
                / snapshot.task_name
                / f"{snapshot.layout_id}.json"
            )
            if qualification is None and legacy_path.exists():
                legacy = read_json(legacy_path)
                if legacy.get("schema") != "agentbench.snapshot-qualification.v1":
                    raise ValueError(
                        "Task/layout qualification fallback only accepts explicit legacy v1"
                    )
                qualification = legacy
            if (
                qualification is None
                and needs_review
                and self.qualification_wait_seconds
            ):
                preview = SnapshotOracle(self.root, truth_mode="legacy")
                _, pending = preview.build(snapshot)
                template = self.qualification_template(snapshot, pending)
                write_new(
                    snapshot.public_root.parent / "private/qualification_request.json",
                    dict(
                        qualification=template,
                        output_path=str(path),
                        review_before_candidate_answers=True,
                    ),
                )
                deadline = time.monotonic() + self.qualification_wait_seconds
                last_heartbeat = 0
                while not path.exists():
                    if time.monotonic() >= deadline:
                        raise QualificationRequired(
                            "Initial snapshot qualification was not supplied before VQA"
                        )
                    if self.heartbeat and time.monotonic() - last_heartbeat >= 30:
                        self.heartbeat()
                        last_heartbeat = time.monotonic()
                    time.sleep(0.25)
                qualification = store.load_exact(
                    snapshot.task_name, snapshot.layout_id, content_binding
                )
        if qualification is not None:
            validate_qualification(qualification, snapshot, base, **pins)
        measured = actual_centers(
            snapshot.private["layout"], snapshot.private["objects"], self.assets
        )
        items, questions = [], []
        for source in base:
            item = copy.deepcopy(source)
            approved_public = self.public[item["instance_id"]]
            instruction_matches = (
                "public_instruction_en" not in approved_public
                or approved_public["public_instruction_en"]
                == snapshot.public["instruction"]
            )
            qualified = (exact_rgb and instruction_matches) or qualification is not None
            if qualification:
                annotation = qualification["questions"][item["question_id"]]
                item["eligibility"] = copy.deepcopy(annotation["eligibility"])
                item["reference"] = copy.deepcopy(annotation["reference"])
                for key in ("required_object_labels", "exempt_object_labels"):
                    item[key] = copy.deepcopy(annotation.get(key, []))
            if not qualified:
                item["eligibility"] = dict(
                    status="pending",
                    reason="current RGB or instruction requires snapshot-bound visibility/semantic qualification",
                )
            if item["scoring_type"] == "point3d_2cm":
                for key in ("objects", "exempt_objects"):
                    for obj in item["reference"].get(key, []):
                        current = measured[obj["id"]]
                        if not current["exists"]:
                            raise ValueError(
                                "Reference object is absent from actual initialization"
                            )
                        obj["center_m"] = current["center_m"]
                item["reference"][
                    "center_definition"
                ] = "complete local geometric bbox midpoint transformed by current measured initial pose"
            item["runtime_snapshot_sha256"] = binding
            item["qualification_content_sha256"] = content_binding
            item["annotation_evidence"] = dict(
                method="runtime measured snapshot and bound qualification",
                layout_sha256=layout_hash,
                view_sha256=observed,
                exact_reviewed_rgb=exact_rgb,
                qualification_supplied=qualification is not None,
                approved_instruction_matches=instruction_matches,
                qualification_schema=(
                    qualification.get("schema") if qualification else None
                ),
                qualification_sha256=(
                    fingerprint(qualification) if qualification else None
                ),
                qualification_source=qualification_source(
                    qualification, qualified=qualified, exact_reviewed_rgb=exact_rgb
                ),
            )
            public = copy.deepcopy(approved_public)
            public["images"] = copy.deepcopy(snapshot.public["images"])
            if "public_measurements" in public:
                public["public_measurements"] = copy.deepcopy(
                    snapshot.public["measurements"]
                )
            if "public_instruction_en" in public:
                public["public_instruction_en"] = snapshot.public["instruction"]
            if "structured_reference" in source or public.get(
                "answer_protocol_version"
            ):
                # Compile after review and measured XYZ, never reuse stale canonical gold.
                from .structured_reference import compile_item

                item = compile_item(item)
            # Only this whitelist travels to the model; items remain evaluator-only.
            items.append(item)
            questions.append(public)
        load("hybrid_rollout.robodojo.vqa_formal.schema").validate_manifest(
            {"items": items}
        )
        if self.question_ids is not None:
            if not self.question_ids <= {q["question_id"] for q in items}:
                raise ValueError("Smoke question selection is absent from this task")
            questions = [q for q in questions if q["question_id"] in self.question_ids]
            items = [q for q in items if q["question_id"] in self.question_ids]
        return questions, items
