"""Freeze causal process probes, with private truth and bounded public images.

This module never starts a simulator or a model. Checkpoint and image sampling
are deterministic, independent of candidate answers, and recorded in the seal.
"""

from __future__ import annotations

import copy
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .process_grounding import ground_scene, remap_action, action_has_grounding
from .process_evidence import _observation, _public_measurements
from .process_questions import (
    SAMPLED_HISTORY_POLICY,
    CLOCK_KEYS,
    PREFIX_SCHEMA,
    build_c2_question,
    build_c3a_question,
    build_c3b_question,
    validate_public_prefix,
)
from .process_semantics import SemanticSession
from .storage import (
    file_sha,
    fingerprint,
    read_json,
    seal_directory,
    write_bytes_new,
    write_new,
)

VERSION = "agentbench.process-probes.v1"
POLICY = {
    "checkpoint_policy": "uniform_positive_control_steps.v1",
    "maximum_checkpoints": 6,
    "history_policy": SAMPLED_HISTORY_POLICY,
    "maximum_past_head_frames": 6,
    "current_views": ["cam_head", "cam_left_wrist", "cam_right_wrist"],
    "history_selection": "initial and recorded causal semantic anchors, then uniform past frames; evenly thin anchors if budget exceeded",
    "object_identity": "oracle-assisted projected instance centres; generic physical kind only; no task roles, labels, goals or visibility assertion",
    "candidate_policy": "one to three legal actions plus typed alternative instances; seeded hash ordering; all displayed legal actions accepted",
    "failure_policy": "record exclusions; never invent a reference or issue a paid request for an ineligible item",
    "terminal_policy": "exclude all checkpoints with a confirmed native success or termination receipt; report final execution separately",
}
POLICY_SHA256 = fingerprint(POLICY)


def uniform_steps(steps, count):
    steps = sorted(set(steps))
    if count < 1 or not steps:
        return []
    if len(steps) <= count:
        return steps
    if count == 1:
        return [steps[-1]]
    return [steps[(i * (len(steps) - 1)) // (count - 1)] for i in range(count)]


def select_checkpoints(control_steps):
    if type(control_steps) is not int or control_steps < 0:
        raise ValueError("nonnegative_control_steps_required")
    return uniform_steps(range(1, control_steps + 1), POLICY["maximum_checkpoints"])


def select_history(cutoff, anchors=()):
    if type(cutoff) is not int or cutoff < 0:
        raise ValueError("nonnegative_cutoff_required")
    past = (
        sorted({0, *(x for x in anchors if type(x) is int and 0 <= x < cutoff)})
        if cutoff
        else []
    )
    budget = POLICY["maximum_past_head_frames"]
    past = uniform_steps(past, budget)
    for step in uniform_steps(range(cutoff), budget):
        if len(past) < budget and step not in past:
            past.append(step)
    return sorted(past) + [cutoff]


def _action_valid(action, operators, objects):
    # Share the same restricted schema interpreter as paid inference/scoring.
    from .process_campaign import _matches

    operator = next((o for o in operators if o["skill"] == action.get("skill")), None)
    if operator is None or set(action) != {"skill", "object", "parameter"}:
        return False
    if operator["object_mode"] == "none" and action["object"] is not None:
        return False
    if operator["object_mode"] == "required" and action["object"] not in objects:
        return False
    return _matches(action["parameter"], operator["parameter_schema"])


def select_candidates(legal, space, seed):
    unique = lambda rows: list({fingerprint(a): a for a in rows}.values())
    legal = unique(legal)
    legal_hashes = {fingerprint(a) for a in legal}
    wrong = unique([a for a in space if fingerprint(a) not in legal_hashes])
    order = lambda a: fingerprint([seed, a])
    legal.sort(key=order)
    wrong.sort(key=order)
    if not legal or not wrong or len(legal) + len(wrong) < 4:
        return None, []
    good_count = min(3, len(legal), 1 + int(fingerprint(seed)[:8], 16) % 3)
    good_count = max(good_count, 4 - len(wrong))
    selected = legal[:good_count] + wrong[: 4 - good_count]
    selected.sort(key=lambda a: fingerprint(["shuffle", seed, a]))
    candidates, correct = [], []
    for identifier, action in zip("ABCD", selected):
        candidates.append(
            dict(
                action_id=identifier,
                description=json.dumps(action, sort_keys=True, separators=(",", ":")),
                **action,
            )
        )
        if fingerprint(action) in legal_hashes:
            correct.append(identifier)
    return candidates, correct


def _materialize_prefix(root, output, source_prefix, steps):
    prefix = copy.deepcopy(source_prefix)
    prefix["history_policy"] = SAMPLED_HISTORY_POLICY
    prefix["actions"] = []
    prefix["frames"] = [f for f in prefix["frames"] if f["step_id"] in steps]
    for frame in prefix["frames"]:
        images = []
        for descriptor in frame["images"]:
            camera = (
                "cam_head"
                if descriptor["camera"] == "cam_high"
                else descriptor["camera"]
            )
            if frame["step_id"] < prefix["cutoff_step"] and camera != "cam_head":
                continue
            path = (root / descriptor["observation_path"]).resolve(strict=True)
            if not path.is_relative_to(root):
                raise ValueError("source_observation_escaped_episode")
            with np.load(path, allow_pickle=False) as data:
                pixels = data[descriptor["array_key"]]
                if (
                    hashlib.sha256(np.ascontiguousarray(pixels).tobytes()).hexdigest()
                    != descriptor["array_sha256"]
                ):
                    raise ValueError("source_image_changed")
                buffer = io.BytesIO()
                Image.fromarray(pixels).save(buffer, format="PNG")
            relative = f"images/{frame['step_id']:06d}-{camera}.png"
            digest = write_bytes_new(output / relative, buffer.getvalue())
            images.append(dict(camera=camera, path=relative, sha256=digest))
        frame["images"] = images
        # Historical telemetry is unnecessary for visual history, and can be
        # very large. Calibration stays for reproducible identity anchors.
        if frame["step_id"] < prefix["cutoff_step"]:
            frame["measurements"].pop("robot_measured_state", None)
        frame["measurements"]["cameras"] = {
            k: v
            for k, v in frame["measurements"]["cameras"].items()
            if k in {i["camera"] for i in images}
        }
    return validate_public_prefix(prefix)


def _sampled_source(session, cutoff, steps):
    """Read only chosen RGB frames after the session verified the entire seal.

    Source NPZs are rehashed, so a concurrent change cannot inherit the earlier
    verification. We do not decompress every preceding RGB again per question.
    """
    frames, instruction = [], None
    for step in steps:
        row, _ = session._read_frame(step)
        descriptor = row["observation"]
        path = (session.root / descriptor["path"]).resolve(strict=True)
        if (
            not path.is_relative_to(session.root.resolve())
            or file_sha(path) != descriptor["sha256"]
        ):
            raise ValueError("source_observation_changed")
        arrays = _observation(path)
        instruction = arrays["instruction"] if instruction is None else instruction
        if arrays["instruction"] != instruction:
            raise ValueError("task_instruction_changed_in_public_history")
        images = []
        for camera in ("cam_high", "cam_left_wrist", "cam_right_wrist"):
            if step < cutoff and camera != "cam_high":
                continue
            pixels = arrays[camera]
            images.append(
                dict(
                    camera=camera,
                    observation_path=descriptor["path"],
                    array_key=camera,
                    array_sha256=hashlib.sha256(
                        np.ascontiguousarray(pixels).tobytes()
                    ).hexdigest(),
                    shape_hwc=list(pixels.shape),
                    dtype=str(pixels.dtype),
                )
            )
        frames.append(
            dict(
                step_id=step,
                clock={k: row["clock"].get(k) for k in CLOCK_KEYS},
                measurements=_public_measurements(row["measurements"]),
                images=images,
            )
        )
    return dict(
        schema=PREFIX_SCHEMA,
        task_name=session.receipt["task_name"],
        episode_id=session.receipt["episode_id"],
        cutoff_step=cutoff,
        instruction=instruction,
        history_policy=SAMPLED_HISTORY_POLICY,
        frames=frames,
        actions=[],
    )


def build_process_probes(episode, output, *, cutoff_steps=None):
    from .process_identity import resolve_process_rollout_identity

    root, output = Path(episode).resolve(strict=True), Path(output).resolve()
    if output.is_relative_to(root) or root.is_relative_to(output):
        raise ValueError("probes_must_be_outside_sealed_episode")
    if output.exists():
        raise FileExistsError(output)
    session = SemanticSession(root)
    receipt = session.receipt
    if not receipt["verified"]:
        raise ValueError("verified_process_capture_required")
    steps = (
        select_checkpoints(receipt["native_control_steps"])
        if cutoff_steps is None
        else cutoff_steps
    )
    if (
        not isinstance(steps, list)
        or steps != sorted(set(steps))
        or any(
            type(s) is not int or not 0 <= s <= receipt["native_control_steps"]
            for s in steps
        )
    ):
        raise ValueError("ordered_valid_checkpoint_steps_required")
    source_sha = file_sha(root / "EVIDENCE_MANIFEST.json")
    result = read_json(root / "result.json")
    if (
        result.get("task_name") != receipt["task_name"]
        or type(result.get("layout_id")) is not int
    ):
        raise ValueError("sealed_episode_identity_required")
    rollout_identity = resolve_process_rollout_identity(root, verify_seal=False)
    output.mkdir(parents=True)
    rows = []
    for cutoff in steps:
        semantics = session.at(cutoff)
        history = select_history(
            cutoff, semantics["private"].get("history_anchor_steps", [])
        )
        source_prefix = _sampled_source(session, cutoff, history)
        checkpoint = f"step-{cutoff:06d}"
        scratch = output / "evidence" / checkpoint
        prefix = _materialize_prefix(root, scratch, source_prefix, history)
        grounding = ground_scene(root, prefix, semantics["public"]["operators"])
        catalogue, mapping = grounding["public_objects"], grounding["mapping"]
        ids = {obj["object_id"] for obj in catalogue}
        operators = grounding["operators"]
        actions = [
            remap_action(a, mapping) for a in semantics["private"]["legal_actions"]
        ]
        space = [remap_action(a, mapping) for a in semantics["private"]["action_space"]]
        complete_grounding = all(
            _action_valid(a, operators, ids) and action_has_grounding(a, grounding)
            for a in actions
        )
        space = [a for a in space if _action_valid(a, operators, ids)]
        observed_events = semantics["private"].get("observed_actuation_events", [])
        observed_events_grounded = all(e["object"] in mapping for e in observed_events)
        if receipt["task_name"] == "press_by_number":
            initial_buttons = {
                e["object"]
                for e in observed_events
                if e["event"] == "initial_joint_state" and e["step_id"] == 0
            }
            observed_events_grounded = observed_events_grounded and initial_buttons == {
                "button0",
                "button1",
                "button2",
            }
        if observed_events and observed_events_grounded:
            from .process_questions import OBSERVED_EVENT_POLICY

            prefix["observed_event_policy"] = OBSERVED_EVENT_POLICY
            prefix["identity_catalogue"] = catalogue
            prefix["observed_events"] = [
                dict(
                    step_id=e["step_id"],
                    object_id=mapping[e["object"]],
                    event=e["event"],
                    joint_ratios=e["joint_ratios"],
                )
                for e in observed_events
            ]
            validate_public_prefix(prefix)
        candidates, legal_ids = select_candidates(
            actions if complete_grounding else [],
            space,
            [receipt["episode_id"], cutoff, POLICY_SHA256],
        )
        definitions = semantics["public"]["stage_definitions"]
        definitions = [d for d in definitions if d["stage_id"] != "COMPLETE"]
        current_frame = session._read_frame(cutoff)[0]
        environment = current_frame.get("reward_state", {}).get("environment", {})
        terminal = semantics["private"][
            "current_stage"
        ] == "COMPLETE" or environment.get("end_flag") == [True]
        if cutoff:
            action = read_json(root / receipt["actions"][cutoff - 1]["path"])
            terminal = (
                terminal
                or action.get("terminated") is True
                or action.get("success") is True
            )
        c2_ok = (
            semantics["eligibility"]["C2"]["eligible"]
            and not terminal
            and observed_events_grounded
        )
        c3_ok = (
            semantics["eligibility"]["C3"]["eligible"]
            and complete_grounding
            and bool(actions)
            and not terminal
            and observed_events_grounded
        )
        source = dict(
            schema=VERSION,
            task_name=receipt["task_name"],
            layout_id=result["layout_id"],
            episode_id=receipt["episode_id"],
            episode=str(root),
            cutoff_step=cutoff,
            history_steps=history,
            policy_sha256=POLICY_SHA256,
            policy=POLICY,
            source_manifest_sha256=source_sha,
            rollout_identity=rollout_identity,
            semantic_bindings=semantics["source_bindings"],
            task_spec_sha256=semantics["task_spec_sha256"],
            model_inference_calls=0,
            physical_control_steps_added=0,
        )
        for kind in ("C2", "C3A", "C3B"):
            eligible = (
                c2_ok
                if kind == "C2"
                else c3_ok and (kind != "C3A" or candidates is not None)
            )
            reasons = list(
                semantics["eligibility"]["C2" if kind == "C2" else "C3"]["reasons"]
            )
            if not observed_events_grounded:
                reasons.append("observed_actuation_object_identity_unavailable")
            if terminal:
                reasons.append("terminal_checkpoint_execution_reported_separately")
            if kind != "C2" and not complete_grounding:
                reasons.append(
                    "legal_action_object_lacks_supplied_image_anchor_or_schema"
                )
            if kind == "C3A" and candidates is None:
                reasons.append("four_distinct_typed_candidates_unavailable")
            row = dict(
                checkpoint_id=checkpoint,
                cutoff_step=cutoff,
                question_type=kind,
                eligible=eligible,
                reasons=sorted(set(reasons)),
            )
            if not eligible:
                rows.append(row)
                continue
            bundle = output / "probes" / f"{checkpoint}-{kind}"
            (bundle / "private").mkdir(parents=True, mode=0o700)
            for image_path in scratch.glob("images/*.png"):
                write_bytes_new(
                    bundle / "public/images" / image_path.name, image_path.read_bytes()
                )
            if kind == "C2":
                question = build_c2_question(prefix, checkpoint, definitions)
                reference = dict(
                    question_type=kind,
                    correct_stage_id=semantics["private"]["current_stage"],
                    stage_ids=[s["stage_id"] for s in definitions],
                )
            elif kind == "C3A":
                question = build_c3a_question(prefix, checkpoint, candidates)
                reference = dict(question_type=kind, legal_action_ids=legal_ids)
            else:
                question = build_c3b_question(prefix, checkpoint, operators, catalogue)
                reference = dict(
                    question_type=kind, references=actions, partial_credit=[]
                )
            # C3A needs exactly the same identity catalogue as generative C3B;
            # the builder is the sole public-contract authority.
            if kind == "C3A":
                question = build_c3a_question(
                    prefix, checkpoint, candidates, public_objects=catalogue
                )
            reference.update(
                eligibility=dict(status="eligible", reason=None), reached=True
            )
            write_new(bundle / "public/question.json", question)
            write_new(bundle / "private/reference.json", reference)
            write_new(bundle / "private/source.json", source)
            write_new(bundle / "private/semantics.json", semantics)
            write_new(bundle / "private/object_mapping.json", mapping)
            write_new(bundle / "private/grounding.json", grounding)
            seal_directory(bundle)
            row.update(
                probe_root=str(bundle),
                public_input_sha256=question["public_input_sha256"],
                probe_manifest_sha256=file_sha(bundle / "EVIDENCE_MANIFEST.json"),
            )
            rows.append(row)
        write_new(
            scratch / "selection.json",
            dict(source=source, semantics_eligibility=semantics["eligibility"]),
        )
    report = dict(
        schema=VERSION,
        episode=str(root),
        task_name=receipt["task_name"],
        layout_id=result["layout_id"],
        episode_id=receipt["episode_id"],
        source_manifest_sha256=source_sha,
        policy=POLICY,
        policy_sha256=POLICY_SHA256,
        cutoff_steps=steps,
        selection=(
            "frozen_default" if cutoff_steps is None else "explicit_exploratory_cutoffs"
        ),
        rows=rows,
        eligible_items=sum(r["eligible"] for r in rows),
        excluded_items=sum(not r["eligible"] for r in rows),
        model_inference_calls=0,
        physical_control_steps_added=0,
    )
    if file_sha(root / "EVIDENCE_MANIFEST.json") != source_sha:
        raise ValueError("source_episode_changed_during_assembly")
    write_new(output / "probes.json", report)
    seal_directory(output)
    return report
