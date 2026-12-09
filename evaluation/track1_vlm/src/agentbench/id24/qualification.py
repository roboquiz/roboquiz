"""Zero-model initialization evidence; separate from policy qualification."""
from pathlib import Path
import traceback

from ..storage import read_json, seal_directory, write_new


def capture_reset(case, machine, destination, *, gpu=0, locks=None, sim_factory=None, oracle_factory=None,
                  probe_callback=None, allow_shared_gpu=False):
    """Initialize exactly once and retain all evidence, including failures.

    This function never creates a provider/client, reads credentials, or calls a
    policy. The optional explicitly supplied zero-model probe runs on this same
    reset before cleanup/sealing. A captured reset alone is not an online-success
    or action-interface test.
    """
    if type(gpu) is not int or gpu < 0:
        raise ValueError("GPU must be a nonnegative integer")
    from ..runtime.id24_backend import runtime_admission, launch_description
    runtime = runtime_admission(case.id24_record, purpose="zero_model_qualification", locks=locks)
    launch_description(case.id24_record, runtime)
    root = Path(destination)
    root.mkdir(parents=True, exist_ok=False)
    (root / "private").mkdir(mode=0o700)
    write_new(root / "check_request.json", dict(
        schema="agentbench.id24.reset-check-request.v1", case_id=case.id24_record["case_id"],
        binding_sha256=runtime["binding"]["binding_sha256"], gpu=gpu,
        model_calls=0, purpose="zero_model_qualification"))
    if sim_factory is None:
        from ..sim import SimSession
        sim_factory = lambda: SimSession(machine, gpu=gpu, allow_shared_gpu=allow_shared_gpu,
                                        runtime_purpose="zero_model_qualification", id24_execution_locks=locks)
    sim = None
    summary = dict(schema="agentbench.id24.reset-check-result.v1", case_id=case.id24_record["case_id"],
                   status="failed", model_calls=0, qualification_passed=False)
    try:
        sim = sim_factory()
        snapshot = sim.initialize(case, root)
        write_new(root / "public/initial_snapshot.json", snapshot.public)
        write_new(root / "private/initial_truth.json", snapshot.private)
        write_new(root / "private/initial_provenance.json", snapshot.provenance)
        capture = sim.validate_process_capture(snapshot, root)
        write_new(root / "private/capture_check.json", capture)
        if capture.get("verified") is not True:
            raise ValueError("Initial process capture is not verified")
        if oracle_factory is not None:
            oracle = oracle_factory()
            oracle.heartbeat = sim.heartbeat
            questions, items = oracle.build(snapshot)
            write_new(root / "public/questions.json", dict(items=questions))
            write_new(root / "private/grading_manifest.json", dict(items=items))
            write_new(root / "private/initial_dynamic_truth.json", oracle.last_report)
            if callable(getattr(oracle, "qualification_template", None)):
                write_new(root / "private/initial_visual_review_template.json",
                          oracle.qualification_template(snapshot, items))
            if getattr(oracle, "last_visual_review", None) is not None:
                write_new(root / "private/initial_visual_review.json", oracle.last_visual_review)
            summary["vqa_dispatch_ready"] = oracle.last_report.get("dispatch_ready") is True
        if probe_callback is not None:
            summary["probe"] = probe_callback(sim, snapshot, root)
        summary.update(status="initialization_captured", episode_id=snapshot.episode_id,
                       initialization=read_json(root / "private/id24_initialization_check.json"))
    except Exception as error:
        summary.update(error_type=type(error).__name__, reason=str(error))
        write_new(root / "private/check_failure.json", dict(
            error_type=type(error).__name__, reason=str(error), traceback=traceback.format_exc().splitlines()))
    finally:
        if sim is not None:
            try:
                sim.close()
            except Exception as error:
                summary.update(status="failed", close_error=type(error).__name__ + ": " + str(error))
        write_new(root / "check_result.json", summary)
        seal_directory(root)
    return summary


def recompile_initial_items(capture, case, oracle):
    """(questions, items) of a sealed zero-model capture, compiled again by ``oracle``; no simulator, no model.

    A capture's own grading manifest reflects the case calibration of its run. The release's calibration tables are
    built from those captures afterwards, so the bank and the readiness check recompile with them.
    """
    from ..contracts import InitialSnapshot
    from ..native16.archive import _json, _source
    root, entries = _source(Path(capture))
    check = _json(root, "check_result.json", entries)
    snapshot = InitialSnapshot(check["episode_id"], case["task_name"], case["layout_id"], root / "public",
                               _json(root, "public/initial_snapshot.json", entries),
                               _json(root, "private/initial_truth.json", entries),
                               _json(root, "private/initial_provenance.json", entries))
    return oracle.build(snapshot)
