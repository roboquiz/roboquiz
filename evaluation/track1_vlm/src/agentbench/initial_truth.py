"""Current-scene initial truth with an explicit, tightly bound scalar fallback."""

from __future__ import annotations

import copy
from collections import Counter
from pathlib import Path

from .initial_eligibility import qualify_initial_item
from .initial_perception import (
    compile_perception_reference,
    prepare_runtime_perception_question,
)
from .initial_scene import SceneFactMissing, SceneFacts
from .qualification import validate_initial_review
from .storage import file_sha, fingerprint
from .structured_reference import compile_item
from .structured_protocol import export_runtime_question


ITEM_FIELDS = frozenset(
    {
        "instance_id",
        "task_name",
        "layout_id",
        "question_id",
        "dimension",
        "input_kind",
        "aggregation_group",
        "scoring_type",
        "question_en",
        "template_id",
        "template_parameters",
        "answer_protocol_version",
        "answer_protocol_sha256",
        "answer_schema",
        "answer_schema_id",
    }
)
PUBLIC_FIELDS = frozenset(
    {
        "instance_id",
        "task_name",
        "layout_id",
        "question_id",
        "dimension",
        "input_kind",
        "question_en",
        "template_id",
        "template_parameters",
        "answer_protocol_version",
        "answer_protocol_sha256",
        "answer_schema",
        "answer_schema_id",
        "response_contract",
    }
)


def compiler_bindings(scene, headers, public):
    root = Path(__file__).parent
    names = [
        "initial_truth.py",
        "initial_scene.py",
        "initial_perception.py",
        "initial_fixed_fallback.py",
        "initial_task_rules.py",
        "initial_plan_rules.py",
        "initial_eligibility.py",
        "structured_reference.py",
        "structured_protocol.py",
        "structured_scoring.py",
        "qualification.py",
        "geometry.py",
        "process_semantics.py",
        "runtime/initial_visual_capture.py",
    ]
    files = {name: file_sha(root / name) for name in names if (root / name).is_file()}
    registry = {
        str(p.relative_to(root)): file_sha(p)
        for p in sorted((root / "data").glob("initial_*.json"))
    }
    return dict(
        compiler_sha256=fingerprint(files),
        compiler_files=files,
        source_bindings=copy.deepcopy(scene.source_proof),
        scene_facts_sha256=scene.provenance["scene_facts_sha256"],
        question_contract_sha256=fingerprint(dict(headers=headers, public=public)),
        registry_sha256=fingerprint(registry),
        registries=registry,
        visual_evidence_sha256=scene.provenance.get("visual_evidence_sha256"),
    )


def _dependencies(scene, requirements, exempt_labels=()):
    requirements = copy.deepcopy(requirements)
    semantic = requirements.setdefault("semantic", [])
    for label, trait in sorted(scene.queried_traits):
        if label in exempt_labels:
            continue
        row = dict(label=label, trait=trait, view="any")
        if row not in semantic:
            semantic.append(row)
    # A query can fail at an unknown capability before it returns requirements.
    for label, view, trait in sorted(scene.queried_capabilities):
        kind = "visibility_inventory"
        row = dict(label=label, view=view)
        if trait != "visible":
            row["trait"] = trait
        if row not in requirements.setdefault(kind, []):
            requirements[kind].append(row)
    return requirements


def compile_initial_snapshot(
    snapshot,
    base_items,
    public_by_instance,
    assets,
    *,
    visual_review=None,
    fallback_items=None,
):
    """Return public questions, fresh private gold, and a reproducible audit.

    The input whitelist is intentional: callers cannot accidentally reintroduce
    an old answer, object exemption, eligibility, or annotation through a pack.
    """
    from .initial_task_rules import compile_task_reference

    headers = [
        {k: copy.deepcopy(v) for k, v in row.items() if k in ITEM_FIELDS}
        for row in base_items
    ]
    if not headers or len({row["question_id"] for row in headers}) != len(headers):
        raise ValueError("Initial question scope is empty or repeated")
    public = []
    for row in headers:
        if (row["task_name"], row["layout_id"]) != (
            snapshot.task_name,
            snapshot.layout_id,
        ):
            raise ValueError("Question belongs to a different actual reset")
        source = public_by_instance[row["instance_id"]]
        question = {
            k: copy.deepcopy(v) for k, v in source.items() if k in PUBLIC_FIELDS
        }
        if any(
            question.get(k) != row.get(k)
            for k in (
                "instance_id",
                "question_id",
                "task_name",
                "layout_id",
                "dimension",
            )
        ):
            raise ValueError("Public/private question contract mismatch")
        public.append(question)
    scene = SceneFacts(snapshot, assets)
    # Keep the source pack contract binding unchanged. Parameterized runtime
    # stems receive a separate binding before any truth or candidate answer.
    bindings = compiler_bindings(scene, headers, public)
    preparation_errors = {}
    for index, (header, question) in enumerate(zip(headers, public)):
        try:
            headers[index], public[index] = prepare_runtime_perception_question(
                scene, header, question
            )
        except SceneFactMissing as missing:
            preparation_errors[header["instance_id"]] = missing
    bindings["runtime_question_contract_sha256"] = fingerprint(
        dict(headers=headers, public=public)
    )
    from .initial_fixed_fallback import fallback_binding, fixed_layout_fallback

    bindings["fixed_fallback_sha256"] = fallback_binding(fallback_items or [])
    if visual_review is not None:
        visual_review = validate_initial_review(
            visual_review, snapshot, headers, bindings=bindings
        )
        scene.apply_review(visual_review, items=headers, bindings=bindings)
    items, questions = [], []
    for header, question in zip(headers, public):
        scene.queried_traits.clear()
        scene.queried_capabilities.clear()
        item = copy.deepcopy(header)
        item.update(
            truth_mode="runtime",
            truth_status="unknown",
            reference={},
            required_object_labels=[],
            exempt_object_labels=[],
            requirements={},
        )
        if item["dimension"] in {"B", "C"}:
            question["public_instruction_en"] = snapshot.public["instruction"]
        error = None
        try:
            if item["instance_id"] in preparation_errors:
                raise preparation_errors[item["instance_id"]]
            generated = (
                compile_perception_reference
                if item["dimension"] == "A"
                else compile_task_reference
            )(scene, item, question)
            item.update(copy.deepcopy(generated))
            item = compile_item(item)
            item["truth_status"] = "verified"
        except SceneFactMissing as missing:
            error = dict(reason=missing.reason, labels=missing.labels)
            fallback = fixed_layout_fallback(scene, item, missing, fallback_items or [])
            if fallback is not None:
                item.update(fallback)
                item = compile_item(item)
                item["truth_status"] = "verified"
                error = None
        item["requirements"] = _dependencies(
            scene, item["requirements"], item["exempt_object_labels"]
        )
        verdict = qualify_initial_item(
            scene,
            item["question_id"],
            item["requirements"],
            visual_review=visual_review,
        )
        item["eligibility"] = verdict["eligibility"]
        item["eligibility_proof"] = verdict["proof"]
        if error is not None:
            item["truth_error"] = error
            # Missing factual evidence never becomes an eligible question or a
            # zero-score answer; the question is excluded with its reason.
            if item["eligibility"]["status"] != "ineligible":
                item["eligibility"] = dict(
                    status="ineligible",
                    reason="initial_truth_unavailable:" + error["reason"],
                )
        item["initial_truth_provenance"] = dict(
            mode="runtime",
            bindings_sha256=fingerprint(bindings),
            snapshot_sha256=scene.source_proof["snapshot_sha256"],
            reference_sha256=fingerprint(item["reference"]),
            structured_reference_sha256=fingerprint(item.get("structured_reference")),
            status=item["truth_status"],
            generator=copy.deepcopy(item.pop("provenance", {})),
        )
        question = export_runtime_question(question, item["scoring_type"])
        for key in (
            "answer_protocol_version",
            "answer_protocol_sha256",
            "answer_schema",
            "answer_schema_id",
        ):
            item[key] = copy.deepcopy(question[key])
        question["images"] = copy.deepcopy(snapshot.public["images"])
        if question.get("input_kind") == "images_and_public_calibration":
            question["public_measurements"] = copy.deepcopy(
                snapshot.public["measurements"]
            )
        questions.append(question)
        items.append(item)
    report = dict(
        schema="agentbench.initial-dynamic-truth.v1",
        episode_id=snapshot.episode_id,
        task_name=snapshot.task_name,
        layout_id=snapshot.layout_id,
        bindings=bindings,
        counts=dict(
            total=len(items),
            truth=dict(Counter(i["truth_status"] for i in items)),
            eligibility=dict(Counter(i["eligibility"]["status"] for i in items)),
        ),
        candidate_api_calls=0,
        legacy_reference_used=any(
            i["initial_truth_provenance"]["generator"].get("mode")
            == "fixed_layout_fallback"
            for i in items
        ),
        questions=[
            {
                k: copy.deepcopy(i[k])
                for k in (
                    "question_id",
                    "truth_status",
                    "requirements",
                    "eligibility",
                    "initial_truth_provenance",
                    "eligibility_proof",
                    "truth_error",
                )
                if k in i
            }
            for i in items
        ],
    )
    return questions, items, report
