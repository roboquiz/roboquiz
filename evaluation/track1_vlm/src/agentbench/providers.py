"""Independent VQA contexts and explicitly labelled offline providers."""

from __future__ import annotations

from pathlib import Path
import base64
import copy
import hashlib
import json
from .compat import load
from .storage import fingerprint, read_json
from .structured_protocol import (
    VERSION as STRUCTURED_PROTOCOL_VERSION,
    RUNTIME_VERSION as RUNTIME_STRUCTURED_PROTOCOL_VERSION,
)


PUBLIC_QUESTION_FIELDS = frozenset(
    {
        "instance_id",
        "task_name",
        "layout_id",
        "question_id",
        "dimension",
        "input_kind",
        "question_en",
        "images",
        "public_instruction_en",
        "public_measurements",
        "template_id",
        "parameters",
        "answer_schema_id",
        "answer_schema",
        "answer_protocol",
        "response_contract",
        "template_parameters",
        "answer_protocol_version",
        "answer_protocol_sha256",
    }
)
PUBLIC_CONTRACT_FIELDS = (
    "answer_protocol",
    "template_id",
    "parameters",
    "answer_schema_id",
    "answer_schema",
    "response_contract",
    "template_parameters",
    "answer_protocol_version",
    "answer_protocol_sha256",
)
PRIVATE_FIELD_NAMES = frozenset(
    {
        "private",
        "reference",
        "ground_truth",
        "standard_answer",
        "eligibility",
        "required_object_labels",
        "exempt_object_labels",
        "annotation_evidence",
        "scoring_type",
        "runtime_snapshot_sha256",
        "initial_truth",
        "structured_reference",
        "qualification_content_sha256",
    }
)
# These are public spatial referents in the frozen question templates, not
# evaluator answers. The exception is restricted to the exact template path,
# family and protocol; every other occurrence of "reference" remains private.
PUBLIC_SPATIAL_REFERENTS = {
    "A_RELATIVE_AXIS": frozenset(
        {
            "the shorter board",
            "the mustard-yellow mug",
            "the base containing the slot",
            "the rack",
            "the toaster",
            "the peg base",
            "the other buttons",
        }
    ),
    "A_RELATIVE_POSITION": frozenset(
        {
            "the power strip",
            "the cup",
            "the bottles on the table",
            "the toolbox",
            "the dustpan",
        }
    ),
    "A_RELATIVE_POSITION_AND_ALIGNMENT": frozenset({"the gray T pad"}),
    "B_FINAL_RELATION": frozenset({"the rack", "the other bowls"}),
}


def _check_contract(value, *, question=None):
    from .initial_perception import runtime_mug_relation_public

    template_id = value.get("template_id") if isinstance(value, dict) else None
    protocol_version = (
        value.get("answer_protocol_version") if isinstance(value, dict) else None
    )
    dynamic_mug_referent = runtime_mug_relation_public(question)

    def visit(node, path):
        if isinstance(node, dict):
            for key, child in node.items():
                child_path = (*path, key)
                public_referent = (
                    child_path == ("template_parameters", "reference")
                    and protocol_version
                    in (
                        STRUCTURED_PROTOCOL_VERSION,
                        RUNTIME_STRUCTURED_PROTOCOL_VERSION,
                    )
                    and isinstance(template_id, str)
                    and isinstance(child, str)
                    and (
                        child in PUBLIC_SPATIAL_REFERENTS.get(template_id, ())
                        or dynamic_mug_referent
                        and child == question["template_parameters"]["reference"]
                    )
                )
                if key in PRIVATE_FIELD_NAMES and not public_referent:
                    raise ValueError(
                        "Private evaluation fields cannot be a public contract"
                    )
                visit(child, child_path)
        elif isinstance(node, list):
            for index, child in enumerate(node):
                visit(child, (*path, index))

    visit(value, ())


def _legacy_validation_item(question, runner):
    """Validate goal fields before projecting only the pinned validator's copy.

    The pinned runner predates the typed physical/drive-feedback extension. Its
    envelope, instruction, calibration and image guards still apply unchanged;
    model messages below always serialize the original complete public input.
    """
    legacy = {key: value for key, value in question.items() if key in runner.FIELDS}
    measurements = legacy.get("public_measurements")
    robot = (
        measurements.get("robot_measured_state")
        if isinstance(measurements, dict)
        else None
    )
    if not isinstance(robot, dict):
        return legacy
    from .process_questions import (
        GOAL_ROBOT_OPTIONAL_KEYS,
        GOAL_ROBOT_REQUIRED_KEYS,
        ROBOT_KEYS,
        _measurements,
    )

    if not set(robot) & (GOAL_ROBOT_REQUIRED_KEYS | GOAL_ROBOT_OPTIONAL_KEYS):
        return legacy
    # Fail on every unknown field, incomplete extension, malformed vector or
    # changed semantics BEFORE removing anything from the validation-only copy.
    _measurements(measurements)
    legacy = copy.deepcopy(legacy)
    projected = legacy["public_measurements"]
    projected["robot_measured_state"] = {
        key: value
        for key, value in projected["robot_measured_state"].items()
        if key in ROBOT_KEYS
    }
    for camera in projected["cameras"].values():
        camera.pop("rgb_array_sha256", None)  # Already typed; runner predates it.
    return legacy


def messages_for(question: dict, public_root: Path) -> list[dict]:
    """Render the exact public question and response contract for every provider.

    Model messages are constructed field by field; evaluator manifests are never
    accepted. The pinned runner validates image/state whitelists and hashes, but
    its older message builder is deliberately not used for structured questions.
    """
    if not isinstance(question, dict) or set(question) - PUBLIC_QUESTION_FIELDS:
        raise ValueError("Unknown or private question field")
    runner = load("deploy.vqa_formal_run")
    legacy = _legacy_validation_item(question, runner)
    runner.validate_public(dict(schema=runner.SCHEMA, items=[legacy]), public_root)
    if {image["view"] for image in question["images"]} != {
        "cam_head",
        "cam_left_wrist",
        "cam_right_wrist",
    }:
        raise ValueError("Initial VQA requires the three synchronized public views")
    contract = {key: question[key] for key in PUBLIC_CONTRACT_FIELDS if key in question}
    from .initial_perception import (
        MUG_RELATION_QUESTION_ID,
        runtime_mug_relation_public,
        source_mug_relation_public,
    )

    if (
        question.get("question_id") == MUG_RELATION_QUESTION_ID
        and question.get("answer_protocol_version")
        == RUNTIME_STRUCTURED_PROTOCOL_VERSION
        and not runtime_mug_relation_public(question)
        and not source_mug_relation_public(question)
    ):
        raise ValueError("Invalid runtime mug question contract")
    _check_contract(contract, question=question)
    text = question["question_en"]
    if "public_instruction_en" in question:
        text = (
            "Task instruction: "
            + question["public_instruction_en"]
            + "\n\nQuestion: "
            + text
        )
    if "public_measurements" in question:
        text += "\nPublic calibration and measured robot state:\n" + json.dumps(
            question["public_measurements"],
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    if contract:
        text += (
            "\nRequired answer protocol and public response contract:\n"
            + json.dumps(
                contract,
                ensure_ascii=False,
                allow_nan=False,
                sort_keys=True,
                separators=(",", ":"),
            )
        )
    content = [dict(type="text", text=text)]
    root = Path(public_root)
    for image in question["images"]:
        path = root / image["path"]
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != image["sha256"]:
            raise ValueError("Public image changed before message construction")
        mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
        content.extend(
            [
                dict(type="text", text="Initial view: " + image["view"]),
                dict(
                    type="image_url",
                    image_url=dict(
                        url="data:"
                        + mime
                        + ";base64,"
                        + base64.b64encode(data).decode()
                    ),
                ),
            ]
        )
    system = (
        "Answer the visual question in English using the supplied initial images "
        "and public information. Do not use tools. "
        + (
            "Return only one JSON object following the supplied answer schema and response contract."
            if contract
            else "Give your answer directly."
        )
    )
    return [dict(role="system", content=system), dict(role="user", content=content)]


class InitialRequestInvalid(ValueError):
    """Local request construction failed before any initial model dispatch."""

    category = "initial_request_invalid"


def validate_initial_request_scope(questions, public_root):
    """Build every dispatchable request offline; retain only scope/hash proof.

    The caller supplies public questions after eligibility has been resolved.
    No provider, transport, credential, budget reservation or answer is created.
    Images and contracts are revalidated by messages_for at actual dispatch too.
    """
    if not isinstance(questions, list):
        raise InitialRequestInvalid("initial_request_scope_must_be_list")
    rows, seen = [], set()
    for question in questions:
        identifier = question.get("instance_id") if isinstance(question, dict) else None
        if not isinstance(identifier, str) or not identifier or identifier in seen:
            raise InitialRequestInvalid("initial_request_scope_identity_invalid")
        seen.add(identifier)
        try:
            messages = messages_for(question, Path(public_root))
            rows.append(
                dict(
                    instance_id=identifier,
                    public_input_sha256=fingerprint(question),
                    messages_sha256=fingerprint(messages),
                )
            )
        except (ValueError, OSError, KeyError, TypeError, AttributeError):
            raise InitialRequestInvalid("initial_request_construction_failed") from None
    return dict(
        schema="agentbench.initial-request-validation.v1",
        verified=True,
        questions=len(rows),
        public_scope_sha256=fingerprint(questions),
        rows=rows,
        candidate_api_calls=0,
        model_inference_calls=0,
    )


class EmptyValidationProvider:
    """No API call; exercises missing-answer scoring, never a model result."""

    def answer(self, question, public_root):
        return dict(
            status="normal",
            answer_text="",
            model="validation-empty-fixture",
            usage={},
            validation_fixture=True,
        )


class RecordedProvider:
    def __init__(self, path: Path):
        data = read_json(path)
        rows = data["predictions"] if isinstance(data, dict) else data
        self.rows = {row["instance_id"]: row for row in rows}
        if len(self.rows) != len(rows):
            raise ValueError("Duplicate recorded question answers")

    def answer(self, question, public_root):
        row = dict(self.rows[question["instance_id"]])
        row["offline_answer_replay"] = True
        return row


class MiniMaxVQA:
    """Compatibility name; all live VQA uses the same public and reply protocol."""

    def __init__(self, config: dict, credential: str):
        from .gateway import GatewayVQA

        self.config = dict(config)
        self.account_lock = Path(self.config["account_lock"])
        self.config["retry_count"] = 0
        self.provider = GatewayVQA(self.config, credential)
        self.transport = self.provider.transport

    def answer(self, question, public_root):
        result = self.provider.answer(question, public_root)
        result["public_input_sha256"] = fingerprint(question)
        return result
