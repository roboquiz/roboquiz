"""Private, content-bound visibility/semantic review; never a policy input.

Exact reviewed pixels and public calibration can share a review across runs.
Measured object coordinates remain run-local truth and are not review answers.
"""

from __future__ import annotations

import copy
from datetime import datetime
from pathlib import Path

from .storage import fingerprint, read_json, write_new


SCHEMA = "agentbench.snapshot-qualification.v2"


class QualificationRequired(ValueError):
    category = "initial_qualification_required"


def require_qualified(items):
    if not items or any(
        item.get("eligibility", {}).get("status") not in ("eligible", "ineligible")
        for item in items
    ):
        raise QualificationRequired("Initial visibility/semantic review is incomplete")


def fullsnapshot_binding(snapshot):
    """Complete audit identity, including this specific simulator episode."""
    return fingerprint(
        dict(
            episode_id=snapshot.episode_id,
            task_name=snapshot.task_name,
            layout_id=snapshot.layout_id,
            public=snapshot.public,
            private=snapshot.private,
            provenance=snapshot.provenance,
        )
    )


def legacy_snapshot_binding(snapshot):
    # v1 files used exactly this serialization. They do not become reusable v2.
    return fingerprint(
        dict(
            public=snapshot.public,
            private=snapshot.private,
            provenance=snapshot.provenance,
        )
    )


def reviewed_views(snapshot):
    result = {}
    for image in snapshot.public["images"]:
        view, digest = image["view"], image["sha256"]
        if not isinstance(view, str) or not view or view in result:
            raise ValueError("Duplicate or invalid review image view")
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)
        ):
            raise ValueError("Invalid review image checksum")
        result[view] = digest
    if not result:
        raise ValueError("Qualification requires actual initial images")
    return result


def qualification_content_binding(
    snapshot, *, reference_pack_sha256, question_contract_sha256, asset_geometry_sha256
):
    """Canonical review input: no episode UUID, output path or measured XYZ.

    All public measurements (including calibration and robot state) are exact;
    no tolerance/rounding can silently reuse a different model observation.
    """
    return fingerprint(
        dict(
            schema=SCHEMA,
            task_name=snapshot.task_name,
            layout_id=snapshot.layout_id,
            layout_sha256=snapshot.provenance["layout_sha256"],
            instruction=snapshot.public["instruction"],
            view_sha256=reviewed_views(snapshot),
            public_measurements=snapshot.public.get("measurements", {}),
            reference_pack_sha256=reference_pack_sha256,
            question_contract_sha256=question_contract_sha256,
            asset_geometry_sha256=asset_geometry_sha256,
        )
    )


def _source(snapshot, items, pins):
    return dict(
        task_name=snapshot.task_name,
        layout_id=snapshot.layout_id,
        layout_sha256=snapshot.provenance["layout_sha256"],
        reference_pack_sha256=pins["reference_pack_sha256"],
        question_contract_sha256=pins["question_contract_sha256"],
        asset_geometry_sha256=pins["asset_geometry_sha256"],
        question_ids=sorted(item["question_id"] for item in items),
    )


def qualification_template(snapshot, items, **pins):
    """A pending preparation artifact. Its existence is never approval."""
    if not items or len({q["question_id"] for q in items}) != len(items):
        raise ValueError("Qualification source question scope is empty or repeated")
    return dict(
        schema=SCHEMA,
        content_sha256=qualification_content_binding(snapshot, **pins),
        prepared_snapshot_sha256=fullsnapshot_binding(snapshot),
        source=_source(snapshot, items, pins),
        reviewer=None,
        questions={
            item["question_id"]: dict(
                eligibility=dict(
                    status="pending",
                    reason="Review actual initial RGB and task semantics",
                ),
                reference=copy.deepcopy(item["reference"]),
                required_object_labels=copy.deepcopy(
                    item.get("required_object_labels")
                    or (
                        [obj["id"] for obj in item["reference"].get("objects", [])]
                        if item["scoring_type"] == "point3d_2cm"
                        else []
                    )
                ),
                exempt_object_labels=copy.deepcopy(
                    item.get("exempt_object_labels")
                    or (
                        [
                            obj["id"]
                            for obj in item["reference"].get("exempt_objects", [])
                        ]
                        if item["scoring_type"] == "point3d_2cm"
                        else []
                    )
                ),
                reference_provenance=dict(
                    method="unreviewed", description="Pending preparation template"
                ),
            )
            for item in items
        },
    )


def _labels(value, name, known):
    if not isinstance(value, list) or any(
        not isinstance(x, str) or not x for x in value
    ):
        raise ValueError(f"Invalid {name}")
    if len(set(value)) != len(value) or not set(value) <= known:
        raise ValueError(f"Repeated or unknown {name}")
    return set(value)


def _known_labels(snapshot):
    return {
        obj["label"]
        for kind in ("Rigid", "Geometry", "Articulation", "Garment", "Fluid", "Dynamic")
        for group in snapshot.private["layout"].get(kind, {}).values()
        for obj in group
    }


def validate_qualification(qualification, snapshot, items, **pins):
    """Validate an explicit human/audited review, including complete gold scope."""
    if not isinstance(qualification, dict):
        raise ValueError("Invalid snapshot qualification")
    schema = qualification.get("schema")
    if schema == "agentbench.snapshot-qualification.v1":
        if qualification.get("snapshot_sha256") != legacy_snapshot_binding(snapshot):
            raise ValueError("Qualification belongs to another initial snapshot")
    elif schema == SCHEMA:
        if qualification.get("content_sha256") != qualification_content_binding(
            snapshot, **pins
        ):
            raise ValueError("Qualification belongs to another reviewed content")
        if qualification.get("source") != _source(snapshot, items, pins):
            raise ValueError("Qualification source protocol or question scope differs")
        reviewer = qualification.get("reviewer")
        if (
            not isinstance(reviewer, dict)
            or not isinstance(reviewer.get("identity"), str)
            or not reviewer["identity"].strip()
        ):
            raise ValueError("Qualification reviewer provenance is missing")
        if reviewer.get("method") not in (
            "human_review",
            "assistant_visual_review",
            "audited_visual_oracle",
        ):
            raise ValueError("Qualification review method is not approved")
        if reviewer["method"] == "assistant_visual_review":
            if any(
                not isinstance(reviewer.get(field), str) or not reviewer[field].strip()
                for field in ("model_identity", "source")
            ):
                raise ValueError(
                    "Assistant visual review needs explicit model and data-preparation source"
                )
            if reviewer.get("independent_of_candidate") is not True:
                raise ValueError(
                    "Assistant visual review must be independent of candidate answers"
                )
        try:
            date = datetime.fromisoformat(
                reviewer["reviewed_utc"].replace("Z", "+00:00")
            )
            if date.tzinfo is None:
                raise ValueError
        except (KeyError, TypeError, AttributeError, ValueError):
            raise ValueError("Qualification review date lacks timezone") from None
        evidence = reviewer.get("evidence")
        if not isinstance(evidence, list) or any(
            not isinstance(row, dict) for row in evidence
        ):
            raise ValueError("Qualification review image evidence is missing")
        evidence_views = [row.get("view") for row in evidence]
        if (
            any(not isinstance(view, str) or not view for view in evidence_views)
            or len(set(evidence_views)) != len(evidence_views)
            or {row.get("view"): row.get("sha256") for row in evidence}
            != reviewed_views(snapshot)
        ):
            raise ValueError("Qualification review evidence differs from actual images")
        if reviewer["method"] == "audited_visual_oracle":
            implementation = reviewer.get("implementation_sha256")
            if (
                not isinstance(implementation, str)
                or len(implementation) != 64
                or any(c not in "0123456789abcdef" for c in implementation)
            ):
                raise ValueError("Audited visual oracle implementation is not pinned")
    else:
        raise ValueError("Unsupported snapshot qualification schema")
    annotations = qualification.get("questions")
    if not isinstance(annotations, dict) or set(annotations) != {
        q["question_id"] for q in items
    }:
        raise ValueError("Qualification does not cover the approved question scope")
    known = _known_labels(snapshot)
    for source in items:
        annotation = annotations[source["question_id"]]
        if not isinstance(annotation, dict):
            raise ValueError("Invalid question review")
        eligibility = annotation.get("eligibility", {})
        if not isinstance(eligibility, dict) or eligibility.get("status") not in (
            "eligible",
            "ineligible",
        ):
            raise QualificationRequired("Qualification is still pending")
        if (
            not isinstance(eligibility.get("reason"), str)
            or not eligibility["reason"].strip()
        ):
            raise ValueError("Reviewed question eligibility needs a reason")
        reference = annotation.get("reference")
        if not isinstance(reference, dict) or not set(source["reference"]) <= set(
            reference
        ):
            raise ValueError("Qualification reference is incomplete")
        if schema == SCHEMA:
            provenance = annotation.get("reference_provenance")
            if (
                not isinstance(provenance, dict)
                or provenance.get("method")
                not in (
                    "manual_rgb_review",
                    "human_review",
                    "measured_scene",
                    "approved_layout_semantics",
                    "audited_visual_oracle",
                )
                or not isinstance(provenance.get("description"), str)
                or not provenance["description"].strip()
            ):
                raise ValueError("Question reference provenance is missing")
            if any(
                key not in annotation
                for key in ("required_object_labels", "exempt_object_labels")
            ):
                raise ValueError("Question object review scope is incomplete")
        required = _labels(
            annotation.get("required_object_labels", []),
            "required object labels",
            known,
        )
        exempt = _labels(
            annotation.get("exempt_object_labels", []), "exempt object labels", known
        )
        if required & exempt:
            raise ValueError("Required and exempt object labels overlap")
        if source["scoring_type"] == "point3d_2cm":
            if any(
                reference.get(key) != source["reference"].get(key)
                for key in ("frame", "tolerance_m")
            ):
                raise ValueError("Qualification cannot change coordinate scoring rules")
            object_ids = {}
            for key in ("objects", "exempt_objects"):
                values = reference.get(key, [])
                if not isinstance(values, list) or any(
                    not isinstance(obj, dict) or not isinstance(obj.get("id"), str)
                    for obj in values
                ):
                    raise ValueError("Incomplete coordinate object reference")
                object_ids[key] = _labels([obj["id"] for obj in values], key, known)
            if object_ids["objects"] & object_ids["exempt_objects"]:
                raise ValueError("Required and exempt coordinate objects overlap")
            if schema == SCHEMA and (
                required != object_ids["objects"]
                or exempt != object_ids["exempt_objects"]
            ):
                raise ValueError(
                    "Coordinate object reference disagrees with label scope"
                )
    return qualification


def qualification_source(qualification, *, qualified, exact_reviewed_rgb):
    """Private provenance summary; visual preparation is never a scoring Judge."""
    if qualification is not None:
        if qualification["schema"] == "agentbench.snapshot-qualification.v1":
            return dict(
                method="legacy_exact_snapshot_review",
                reviewer_identity=None,
                role="initial_visibility_and_semantic_data_preparation",
            )
        reviewer = qualification["reviewer"]
        return dict(
            method=reviewer["method"],
            reviewer_identity=reviewer["identity"],
            model_identity=reviewer.get("model_identity"),
            source=reviewer.get("source"),
            independent_of_candidate=reviewer.get("independent_of_candidate"),
            role="initial_visibility_and_semantic_data_preparation",
        )
    return dict(
        method=(
            "frozen_exact_rgb_annotations"
            if qualified and exact_reviewed_rgb
            else "pending"
        ),
        reviewer_identity=None,
        role="initial_visibility_and_semantic_data_preparation",
    )


class QualificationStore:
    """Immutable exact-content reviews; no task/layout-only fallback for v2."""

    def __init__(self, root):
        self.root = Path(root)

    def path(self, task_name, layout_id, content_sha256):
        if (
            not isinstance(task_name, str)
            or Path(task_name).name != task_name
            or task_name in ("", ".", "..")
        ):
            raise ValueError("Invalid qualification task path")
        if type(layout_id) is not int or layout_id < 0:
            raise ValueError("Invalid qualification layout")
        if (
            not isinstance(content_sha256, str)
            or len(content_sha256) != 64
            or any(c not in "0123456789abcdef" for c in content_sha256)
        ):
            raise ValueError("Invalid qualification content checksum")
        return self.root / task_name / str(layout_id) / f"{content_sha256}.json"

    def load_exact(self, task_name, layout_id, content_sha256):
        path = self.path(task_name, layout_id, content_sha256)
        if not path.exists():
            return None
        value = read_json(path)
        if (
            value.get("schema") not in {SCHEMA, DYNAMIC_REVIEW_SCHEMA}
            or value.get("content_sha256") != content_sha256
        ):
            raise ValueError("Qualification store key differs from content")
        return value

    def save_reviewed(self, qualification, snapshot, items, **pins):
        validate_qualification(qualification, snapshot, items, **pins)
        if qualification["schema"] != SCHEMA:
            raise ValueError(
                "Legacy qualifications cannot enter reusable content store"
            )
        path = self.path(
            snapshot.task_name, snapshot.layout_id, qualification["content_sha256"]
        )
        write_new(path, qualification)
        return path

    def save_initial_review(self, review, snapshot, items, *, bindings):
        validated = validate_initial_review(review, snapshot, items, bindings=bindings)
        path = self.path(
            snapshot.task_name, snapshot.layout_id, validated["content_sha256"]
        )
        write_new(path, validated)
        return path


DYNAMIC_REVIEW_SCHEMA = "agentbench.initial-visual-review.v3"


def initial_review_content_binding(snapshot, items, *, bindings):
    """Bind current facts and compiler versions; old answers are not inputs."""
    return fingerprint(
        dict(
            schema=DYNAMIC_REVIEW_SCHEMA,
            snapshot_sha256=fullsnapshot_binding(snapshot),
            question_ids=sorted(item["question_id"] for item in items),
            bindings=bindings,
        )
    )


def initial_review_template(snapshot, items, *, bindings):
    """A request for missing observations, never copied legacy gold or approval."""
    return dict(
        schema=DYNAMIC_REVIEW_SCHEMA,
        content_sha256=initial_review_content_binding(
            snapshot, items, bindings=bindings
        ),
        source_bindings=copy.deepcopy(bindings),
        reviewer=None,
        questions={},
        review_requests={
            item["question_id"]: copy.deepcopy(item.get("requirements", {}))
            for item in items
            if item.get("eligibility", {}).get("status") == "pending"
        },
    )


def validate_initial_review(review, snapshot, items, *, bindings):
    """Validate partial independent pixel/trait evidence, never replacement gold."""
    from .storage import encoded

    try:
        encoded(review)
    except (TypeError, ValueError, RecursionError):
        raise ValueError("Initial visual review must be finite JSON") from None
    if (
        not isinstance(review, dict)
        or set(review)
        - {
            "schema",
            "content_sha256",
            "source_bindings",
            "reviewer",
            "questions",
            "review_requests",
        }
        or review.get("schema") != DYNAMIC_REVIEW_SCHEMA
    ):
        raise ValueError(
            "Dynamic initial review v3 is required; legacy gold review is not accepted"
        )
    if (
        review.get("content_sha256")
        != initial_review_content_binding(snapshot, items, bindings=bindings)
        or review.get("source_bindings") != bindings
    ):
        raise ValueError("Initial review belongs to another snapshot/source/compiler")
    reviewer = review.get("reviewer")
    if not isinstance(reviewer, dict) or reviewer.get("method") not in {
        "human_review",
        "assistant_visual_review",
    }:
        raise ValueError("Independent initial visual reviewer is required")
    if (
        not isinstance(reviewer.get("identity"), str)
        or not reviewer["identity"].strip()
        or reviewer.get("independent_of_candidate") is not True
    ):
        raise ValueError(
            "Initial reviewer identity and candidate independence are required"
        )
    if reviewer["method"] == "assistant_visual_review" and any(
        not isinstance(reviewer.get(key), str) or not reviewer[key].strip()
        for key in ("model_identity", "source")
    ):
        raise ValueError("Assistant visual reviewer provenance is missing")
    try:
        stamp = datetime.fromisoformat(reviewer["reviewed_utc"].replace("Z", "+00:00"))
        if stamp.tzinfo is None:
            raise ValueError
    except (KeyError, TypeError, AttributeError, ValueError):
        raise ValueError("Initial review timestamp lacks timezone") from None
    evidence = reviewer.get("evidence")
    if (
        not isinstance(evidence, list)
        or any(not isinstance(row, dict) for row in evidence)
        or len(evidence) != len(reviewed_views(snapshot))
        or {row.get("view"): row.get("sha256") for row in evidence}
        != reviewed_views(snapshot)
    ):
        raise ValueError("Initial review evidence differs from the actual images")
    questions = review.get("questions")
    known_questions = {item["question_id"] for item in items}
    if not isinstance(questions, dict) or not set(questions) <= known_questions:
        raise ValueError("Initial review question scope is invalid")
    labels, views = _known_labels(snapshot), reviewed_views(snapshot)
    global_observations = {}
    for annotation in questions.values():
        if not isinstance(annotation, dict) or set(annotation) - {
            "eligibility",
            "observations",
            "traits",
        }:
            raise ValueError(
                "Initial review cannot replace reference or structured gold"
            )
        eligibility = annotation.get("eligibility")
        if eligibility is not None and (
            not isinstance(eligibility, dict)
            or set(eligibility) != {"status", "reason"}
            or eligibility.get("status") not in {"eligible", "ineligible"}
            or not isinstance(eligibility.get("reason"), str)
            or not eligibility["reason"].strip()
        ):
            raise ValueError("Initial review eligibility override is invalid")
        for kind in ("observations", "traits"):
            rows = annotation.get(kind, [])
            if not isinstance(rows, list):
                raise ValueError("Initial review observations must be lists")
            seen = set()
            for row in rows:
                if not isinstance(row, dict) or set(row) != {
                    "label",
                    "view",
                    "trait",
                    "value",
                    "image_sha256",
                }:
                    raise ValueError("Initial review observation schema is invalid")
                if (
                    row["label"] not in labels
                    or row["view"] not in views
                    or row["image_sha256"] != views[row["view"]]
                    or not isinstance(row["trait"], str)
                    or not row["trait"]
                    or len(row["trait"]) > 80
                ):
                    raise ValueError(
                        "Initial review observation source/label/trait is invalid"
                    )
                if kind == "observations" and type(row["value"]) is not bool:
                    raise ValueError("Initial observable capability must be a boolean")
                if kind == "traits" and (
                    type(row["value"]) not in (str, int, float, bool)
                    or isinstance(row["value"], str)
                    and not row["value"].strip()
                ):
                    raise ValueError("Initial semantic trait must be a finite scalar")
                key = row["label"], row["view"], row["trait"]
                if key in seen:
                    raise ValueError("Repeated initial review observation")
                seen.add(key)
                global_key = kind, *key
                if (
                    global_key in global_observations
                    and global_observations[global_key] != row["value"]
                ):
                    raise ValueError(
                        "Conflicting initial review observations across questions"
                    )
                global_observations[global_key] = row["value"]
    return copy.deepcopy(review)
