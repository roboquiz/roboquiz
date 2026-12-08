"""Keep execution identities while reconciling proven pre-request failures."""

from pathlib import Path

from .common import file_ref, read, require, verify, write


def unsent_evidence(stage):
    stage = Path(stage)
    # These stages failed during panel preparation, before any request existed.
    forbidden = (
        "request",
        "request_binding.json",
        "response_config.json",
        "fresh_config.json",
        "submission.json",
        "execution",
        "result.json",
    )
    require(
        not any((stage / name).exists() for name in forbidden), f"Cannot prove an unsent preparation failure: {stage}"
    )
    require(
        (stage / "context.json").is_file() and (stage / "source_case.json").is_file(),
        "Missing original preparation identity",
    )
    return [file_ref(p) for p in sorted(stage.rglob("*")) if p.is_file()]


def bind_unsent_recovery(stage, trial):
    stage = Path(stage)
    result = read(stage / "result.json")
    require(0 < trial < result["repeat"] == int(stage.name), "Invalid recovery trial")
    skipped = []
    source_sha = file_ref(stage / "source_case.json")["sha256"]
    for repeat in range(trial, result["repeat"]):
        prior = stage.parent / f"{repeat:04d}"
        evidence = unsent_evidence(prior)
        context = read(prior / "context.json")
        require(all(context[k] == result[k] for k in ("case_id", "condition")), "Recovery identity differs")
        require(file_ref(prior / "source_case.json")["sha256"] == source_sha, "Recovery source case differs")
        skipped.append({"stage": str(prior), "files": evidence})
    record = {
        "schema": "decision_replay.comparison_trial.v1",
        "case_id": result["case_id"],
        "condition": result["condition"],
        "execution_repeat": result["repeat"],
        "comparison_trial": trial,
        "result": file_ref(stage / "result.json"),
        "skipped_unsent_stages": skipped,
        "basis": "earlier engineering identities never reached request construction; no outcome-selected repeat",
    }
    write(stage / "comparison_trial.json", record)
    return record


def resolve(stage, result):
    stage = Path(stage)
    path = stage / "comparison_trial.json"
    if not path.exists():
        return result["repeat"], None
    binding = read(path)
    verify(binding["result"])
    require(binding["result"] == file_ref(stage / "result.json"), "Trial binds a different result")
    require(all(binding[k] == result[k] for k in ("case_id", "condition")), "Trial identity differs")
    trial = binding["comparison_trial"]
    require(0 < trial < binding["execution_repeat"] == result["repeat"] == int(stage.name), "Invalid comparison trial")
    expected = [str(stage.parent / f"{i:04d}") for i in range(trial, result["repeat"])]
    require(
        [x["stage"] for x in binding["skipped_unsent_stages"]] == expected,
        "Every skipped engineering identity must be evidenced",
    )
    for skipped in binding["skipped_unsent_stages"]:
        require(unsent_evidence(skipped["stage"]) == skipped["files"], "Unsent evidence changed")
    return trial, file_ref(path)
