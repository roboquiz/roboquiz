"""Bind a renewed original forecast endpoint without changing frozen model inputs."""

from pathlib import Path

from .common import file_ref, read, require, verify


def closeout(client):
    client = Path(client)
    closed = client.with_name("closed.json")
    if closed.exists():
        return file_ref(closed)
    platform = client.with_name("platform_closeout.json")
    if not platform.exists():
        deployment = client.parent.parent.name
        successors = {"native_lingbot_v9": ("v9", "v10"), "native_lingbot_v10": ("v10", "v11")}
        if deployment not in successors:
            return None
        retired, renewed = successors[deployment]
        home = client.parent.parent.parent
        outage = home / f"lingbot_{retired}_unreachable.json"
        replacement = home / f"lingbot_{renewed}_qualified_route.json"
        if not (outage.is_file() and replacement.is_file()):
            return None
        evidence = read(outage)
        qualified = read(replacement)
        if retired == "v9":
            platform_closed = (
                evidence["platform_status"] == "JobNotFound"
                and len({request_id for query in evidence["request_ids"] for request_id in query}) >= 2
            )
        else:
            receipts = evidence["platform_receipts"]
            platform_closed = evidence["platform_status"] == "ManualTermination" and len(receipts) == 2 and all(
                {"status: ManualTermination", "podphase: Failed", "status: Stopped"} <= set(receipt)
                and any(line.startswith("finishedat: ") for line in receipt)
                for receipt in receipts
            )
        require(evidence["client"] == file_ref(client)
                and platform_closed and evidence["health_unreachable"] is True
                and read(verify(evidence["submission"])["path"])["job_id"] == evidence["job_id"]
                and qualified["outage"] == file_ref(outage),
                "Unavailable service evidence does not bind this deployment")
        for key in ("client", "ready", "submission"):
            verify(qualified[key])
        return file_ref(outage)
    evidence = read(platform)
    require(evidence["status"] in {"Succeeded", "Failed", "Terminated"}, "Service platform closeout is not terminal")
    require(evidence["client"] == file_ref(client), "Service platform closeout uses a different client")
    verify(evidence["submission"])
    require(
        read(evidence["submission"]["path"])["job_id"] == evidence["job_id"],
        "Service platform closeout uses a different job",
    )
    return file_ref(platform)


def resolve(run, original):
    original = Path(original)
    closed = closeout(original)
    if not closed:
        return original, None
    pointer = Path(run) / "followup_service/active.json"
    require(pointer.exists(), "Original followup service expired; no qualified replacement is available")
    route = read(pointer)
    for key in ("client", "ready"):
        verify(route[key])
    client = Path(route["client"]["path"])
    require(closeout(client) is None, "Renewed followup service already expired")
    old_ready = read(original.with_name("ready.json"))
    new_ready = read(route["ready"]["path"])
    before, after = old_ready["capabilities"], new_ready["capabilities"]
    keys = (
        "schema",
        "model_id",
        "action_contract",
        "physical_fps",
        "action_steps",
        "history_frames",
        "history_stride",
        "camera_order",
        "output_offsets",
        "denoise_steps",
    )
    require(all(before[k] == after[k] for k in keys), "Renewal changes original followup model semantics")
    require(
        before["audit"]["expected_weight_sha256"] == after["audit"]["expected_weight_sha256"],
        "Renewal changes checkpoint",
    )
    require(
        read(original)["expected_model_id"] == read(client)["expected_model_id"] == after["model_id"],
        "Client model identity changed",
    )
    return client, dict(
        kind="expired_original_service_same_model_renewal",
        original_client=file_ref(original),
        original_closed=closed,
        original_ready=file_ref(original.with_name("ready.json")),
        replacement_client=route["client"],
        replacement_ready=route["ready"],
        checkpoint_sha256=after["audit"]["expected_weight_sha256"],
        native_contract_equal=True,
        historical_baseline_regenerated=False,
        first_policy_response_unchanged=True,
    )
