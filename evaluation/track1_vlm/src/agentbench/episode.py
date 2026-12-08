"""One benchmark episode: initialize, save truth, initial VQA, control, score.

The order is fixed: truth is written before any model question, every initial
answer is written before execution, and the same reset is handed to the
harness. Outcomes are explicit: ``success`` (RoboDojo native success),
``failure`` (native failure, step limit, budgets, early stop, abandonment,
model protocol limits) or ``infra_error`` (model endpoint, simulator or
evidence failures), which may be rerun later as a new attempt.
"""

from __future__ import annotations

import time
import traceback
from pathlib import Path
from statistics import mean

from .grading import StructuredABCGrader
from .harness import harness_agent
from .models import ModelUnavailable
from .motion_snapshots import build_motion_snapshots
from .sim import SimUnavailable
from .storage import Journal, read_json, seal_directory, utc, write_new
from .vqa import ask_initial_vqa, summarize_answers

RESULT_SCHEMA = "agentbench.episode-result.v4"


def vqa_summary(items, graded) -> dict:
    """Episode-level A/B/C: subgroup means, then dimension means."""
    by_id = {item["instance_id"]: item for item in items}
    groups: dict[str, dict[str, list[float]]] = {}
    scored = [row for row in graded if row["status"] == "scored"]
    for row in scored:
        item = by_id[row["instance_id"]]
        dimension = item["dimension"]
        group = item.get("aggregation_group") or dimension
        groups.setdefault(dimension, {}).setdefault(group, []).append(row["score"])
    dimensions = {
        dimension: mean(mean(scores) for scores in subgroups.values())
        for dimension, subgroups in sorted(groups.items())
    }
    counts: dict[str, int] = {}
    for row in graded:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    return dict(
        A=dimensions.get("A"),
        B=dimensions.get("B"),
        C=dimensions.get("C"),
        composite=(
            mean(dimensions[d] for d in "ABC")
            if set("ABC") <= set(dimensions)
            else None
        ),
        subgroups={
            d: {g: mean(s) for g, s in sub.items()} for d, sub in groups.items()
        },
        format_valid_rate=(
            sum(bool(row.get("format_compliant")) for row in scored) / len(scored)
            if scored
            else None
        ),
        status_counts=counts,
        questions=len(graded),
    )


def classify(control: dict | None) -> tuple[str, str]:
    """Map the control result to (status, end_reason)."""
    if control is None:
        return "infra_error", "control_not_run"
    if control.get("native_status") == "invalid_native_layout":
        return "infra_error", "invalid_native_layout"
    if control.get("native_success") is True:
        return "success", "native_success"
    reason = control.get("end_reason")
    if reason == "native_terminal":
        steps, limit = control.get("native_control_steps"), control.get(
            "native_step_limit"
        )
        if type(steps) is int and type(limit) is int and steps >= limit:
            return "failure", "step_limit"
        return "failure", "native_failure"
    return "failure", reason or "unknown"


def _category(error) -> str:
    if isinstance(error, ModelUnavailable):
        return "model_unavailable:" + error.category
    if isinstance(error, SimUnavailable):
        return "sim:" + error.category
    return getattr(error, "category", None) or type(error).__name__


def instruction_record(root, snapshot) -> dict:
    """The instruction the model received, bound to the runtime receipt."""
    path = Path(root) / "private/instruction_normalization.json"
    public = snapshot.public.get("instruction")
    if not path.is_file():
        return dict(registered=False, model_facing=public)
    receipt = read_json(path)
    if receipt.get("schema") == "agentbench.id24.model-instruction.v1":
        if receipt.get("text") != public or receipt.get("episode_id") != snapshot.episode_id:
            raise SimUnavailable("instruction_receipt_mismatch")
        return dict(registered=True, model_facing=receipt["text"], native=receipt["original_text"],
                    changed=receipt["changed"], rule=receipt["rule"],
                    policy_sha256=receipt["policy_sha256"],
                    case_contract_sha256=receipt["case_contract_sha256"])
    if receipt.get("model_instruction") != public:
        raise SimUnavailable("instruction_receipt_mismatch")
    return dict(
        registered=True,
        model_facing=receipt["model_instruction"],
        native=receipt["original_instruction"],
        changed=receipt["changed"],
        rule=receipt["rule"],
        parameters=receipt["parameters"],
        table_version=receipt["table_version"],
        table_sha256=receipt["table_sha256"],
    )


def run_episode(
    case,
    root,
    *,
    sim,
    client,
    profile,
    budgets,
    reference_root,
    secrets=(),
    oracle_factory=None,
    clock=time.monotonic,
    overlay=None,
    variant=None,
    initial_vqa=True,
) -> dict:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    (root / "private").mkdir(mode=0o700)
    journal = Journal(root / "events.jsonl")
    journal.append(
        "episode_started", task_name=case.task_name, layout_id=case.layout_id
    )
    started = clock()
    result = dict(
        schema=RESULT_SCHEMA,
        task_name=case.task_name,
        layout_id=case.layout_id,
        source_episode_id=case.source_episode_id,
        model=profile.public(),
        budgets=dict(
            max_model_turns=budgets.max_model_turns,
            max_wall_seconds=budgets.max_wall_seconds,
        ),
        started_utc=utc(),
        status=None,
        end_reason=None,
        infra_category=None,
        stage="initialize",
        instruction=None,
        scene=dict(
            source=case.source,
            eval_seed=case.eval_seed if case.native_seed is not None else None,
            native_seed=case.native_seed,
            source_episode_id=case.source_episode_id,
            layout_sha256=case.layout_sha256,
        ),
    )
    items = predictions = control = None
    infra = None
    try:
        snapshot = sim.initialize(case, root)
        result["episode_id"] = snapshot.episode_id
        result["instruction"] = instruction_record(root, snapshot)
        write_new(root / "public/initial_snapshot.json", snapshot.public)
        write_new(root / "private/initial_truth.json", snapshot.private)
        write_new(root / "private/initial_provenance.json", snapshot.provenance)
        capture = sim.validate_process_capture(snapshot, root)
        if not isinstance(capture, dict) or capture.get("verified") is not True:
            raise SimUnavailable("initial_process_capture_unverified")
        journal.append("initialized", episode_id=snapshot.episode_id)

        rec = (getattr(case, "id24_record", None) or {}).get("rec24")
        if rec is None and not initial_vqa and case.source != "unibench_id24":
            # e²RUA RSI on RoboDojo eval scenes: no questions, so no question truth
            # (new tasks have no approved question contracts). ID24 cases keep the
            # benchmark's truth and qualification path unchanged.
            write_new(root / "public/questions.json", dict(items=[]))
            journal.append("initial_vqa_skipped", reason="run_config_initial_vqa_false")
        elif rec is None:
            result["stage"] = "truth"
            if oracle_factory is None:
                from .oracle import SnapshotOracle

                oracle = SnapshotOracle(Path(reference_root), None, truth_mode="runtime")
            else:
                oracle = oracle_factory()
            oracle.heartbeat = sim.heartbeat
            questions, items = oracle.build(snapshot)
            if getattr(oracle, "last_report", None) is not None:
                write_new(root / "private/initial_dynamic_truth.json", oracle.last_report)
            if case.source == "unibench_id24" and getattr(oracle, "last_visual_review", None) is not None:
                write_new(root / "private/initial_visual_review.json", oracle.last_visual_review)
            write_new(root / "private/grading_manifest.json", dict(items=items))
            write_new(root / "public/questions.json", dict(items=questions))
            journal.append("truth_saved", questions=len(questions))
            if case.source == "unibench_id24" and (
                not isinstance(getattr(oracle, "last_report", None), dict)
                or oracle.last_report.get("dispatch_ready") is not True
            ):
                from .qualification import QualificationRequired
                raise QualificationRequired("ID24 actual-reset VQA truth or visibility remains unverified")

            if initial_vqa:
                result["stage"] = "initial_vqa"
                predictions = ask_initial_vqa(
                    client,
                    questions,
                    items,
                    snapshot.public_root,
                    root / "initial",
                    model=profile.model,
                    heartbeat=sim.heartbeat,
                )
                journal.append("initial_vqa_saved", **summarize_answers(predictions))
            else:
                # e²RUA RSI runs measure control only; the model sees no questions.
                journal.append("initial_vqa_skipped", reason="run_config_initial_vqa_false")

        else:
            # Failure recovery (REC24) measures recovery after a replayed
            # failure; it asks no initial VQA questions.
            write_new(root / "public/questions.json", dict(items=[]))
            journal.append("rec24_initial_vqa_not_applicable")

        result["stage"] = "control"
        if overlay is not None:
            journal.append("harness_overlay", sha256=overlay["sha256"], family=overlay["family"],
                           round=overlay["round"])
        if variant is not None:
            journal.append("harness_variant", name=variant["name"], round=variant["round"],
                           plugin_sha256=variant["plugin_sha256"])

        def make_agent(output, goal):
            return harness_agent(
                output,
                client,
                profile,
                goal,
                budgets,
                heartbeat=sim.heartbeat,
                clock=clock,
                secrets=secrets,
                overlay=overlay,
                variant=variant,
                task=case.task_name,
            )

        control = sim.run_control(snapshot, root, make_agent)
        journal.append(
            "control_finished",
            end_reason=control.get("end_reason"),
            native_status=control.get("native_status"),
        )
    except Exception as error:
        infra = _category(error)
        write_new(
            root / "private/failure.json",
            dict(
                stage=result["stage"],
                category=infra,
                exception_type=type(error).__name__,
                traceback=[line for line in traceback.format_exception(error)][-6:],
            ),
        )
        journal.append("infra_error", stage=result["stage"], category=infra)
    finally:
        try:
            sim.close()
        except Exception as error:
            infra = infra or "sim:close_failed"
            journal.append("close_failed", exception_type=type(error).__name__)

    recording = process = None
    if infra is None:
        try:
            recording = sim.verify_recording(root)
        except Exception as error:
            infra = "recording_invalid:" + (
                getattr(error, "category", None) or type(error).__name__
            )
        try:
            process = sim.verify_process_capture(root)
        except Exception as error:
            process = dict(verified=False, error=type(error).__name__)

    motions = None
    if control is not None:
        try:
            motions = build_motion_snapshots(root)
        except Exception as error:
            motions = dict(error=type(error).__name__)

    vqa = None
    if items is not None and predictions is not None:
        graded = StructuredABCGrader().grade(
            items, predictions, root / "initial/grading"
        )
        write_new(root / "initial/graded.json", dict(items=graded))
        vqa = vqa_summary(items, graded)

    if infra is not None:
        status, reason = "infra_error", infra
    else:
        status, reason = classify(control)
    result.update(
        status=status,
        end_reason=reason,
        infra_category=infra,
        stage="finished",
        success=status == "success" if status != "infra_error" else None,
        native=(
            {k: v for k, v in control.items() if k.startswith("native_")}
            if control
            else None
        ),
        progress_score=(control or {}).get("native_progress_score"),
        rec24=(control or {}).get("rec24"),
        agent=(control or {}).get("agent"),
        goal_config=(control or {}).get("goal_config"),
        vqa=vqa,
        recording=recording,
        process_evidence=process,
        motion_snapshots=motions,
        elapsed_seconds=round(clock() - started, 3),
        finished_utc=utc(),
    )
    write_new(root / "result.json", result)
    journal.append("episode_finished", status=status, end_reason=reason)
    try:
        seal_directory(root, name="manifest.json")
    except Exception:
        pass
    return result


def load_result(root) -> dict | None:
    path = Path(root) / "result.json"
    return read_json(path) if path.is_file() else None
