"""The same frozen official VLM route for new conditions; credentials remain external."""

import hashlib
import json
from pathlib import Path
import sys
import time

from .backend import SOURCE
from .binding import wire
from .common import file_ref, read, require, verify, write
from .deepseek_files import INLINE_LIMIT, prepare_request as prepare_file_request


def validate_response(record):
    """Receiving HTTP headers does not prove a complete model response body."""
    body = record.get("response")
    choices = body.get("choices") if isinstance(body, dict) else None
    require(
        record.get("status") == 200
        and record.get("error") is None
        and isinstance(choices, list)
        and len(choices) == 1
        and isinstance(choices[0], dict)
        and isinstance(choices[0].get("message"), dict)
        and isinstance(choices[0].get("finish_reason"), str),
        "Incomplete VLM response body; retain transport evidence, never treat headers as a policy decision",
    )
    return choices[0]


def send(run, stage):
    run, stage = Path(run), Path(stage)
    contract = read(run / "run.json")["new_requests_route"]
    require(
        contract
        == {
            "route": "deepseek_official",
            "endpoint": "https://api.deepseek.com/chat/completions",
            "model": "deepseek-flash",
            "concurrency": 1,
        },
        "VLM route/config drift",
    )
    concurrency = 1
    concurrency_config = run / "api_concurrency.json"
    concurrency_evidence = None
    if concurrency_config.exists():
        value = read(concurrency_config)
        verify(value["authorization"])
        authorization = read(value["authorization"]["path"])
        require(
            authorization["run_root"] == str(run) and authorization["maximum_concurrent_A800_cards"] == 16,
            "API concurrency requires the explicit resource extension",
        )
        concurrency = value["maximum_inflight"]
        require(concurrency in (1, 2, 4, 8), "Unsupported API concurrency step")
        concurrency_evidence = file_ref(concurrency_config)
    request = stage / "request"
    require(not (request / "requests").exists(), "A sent request cannot be retried in the same identity")
    proof = read(request / "preparation.json")
    body = wire(read(request / "prepared_request.json"))
    raw_sha = hashlib.sha256(json.dumps(body, ensure_ascii=False).encode()).hexdigest()
    require(
        raw_sha == proof["prepared_body_sha256"] and body["model"] == contract["model"], "Prepared wire request changed"
    )
    sys.path.insert(0, SOURCE + "/src")
    from pyrualean_forecast import gateway

    key = "./runs/credentials"
    gateway.ROUTES["decision_replay_official"] = dict(
        gateway.ROUTES["gateway"],
        endpoint=contract["endpoint"],
        model=contract["model"],
        key_file=key,
        key_var="DEEPSEEK_API_KEY",
        legacy_key_file=None,
        slot_dir=str(run / "api_slots"),
        inflight_cap=concurrency,
        initial_inflight=concurrency,
        expected_model_prefix="deepseek",
        purpose="decision_replay_pipeline_acceptance",
    )
    usage = run / "api_usage"
    usage.mkdir(exist_ok=True)
    if not (usage / "api_usage.json").exists():
        write(usage / "api_usage.json", dict(gateway.EMPTY_USAGE, purpose="decision_replay_pipeline_acceptance"))
    campaign = (run / "campaign.json").exists()
    cap = len(read(run / "case_order.json")["case_ids"]) * 8 if campaign else 8
    require(read(usage / "api_usage.json")["requests"] < cap, "Declared request count guard exhausted")
    tr = gateway.GatewayTransport(
        request / "requests",
        route="decision_replay_official",
        split="development",
        usage_root=usage,
        local_usage=None,
        deadline=time.time() + 900,
    )
    original = tr.opener
    file_transfer = request / "official_files_transfer.json"

    class ExactOpener:
        def open(self, req, timeout):
            require(
                req.full_url == contract["endpoint"] and hashlib.sha256(req.data).hexdigest() == raw_sha,
                "Wire/endpoint mismatch",
            )
            if len(req.data) > INLINE_LIMIT:
                req = prepare_file_request(req, original, run / "official_files_cache_v1", file_transfer)
            return original.open(req, timeout=timeout)

    tr.opener = ExactOpener()
    tr(contract["endpoint"], body, 600)
    responses = list((request / "requests").glob("response_*.json"))
    require(len(responses) == 1, "Expected one preserved response attempt")
    result = read(responses[0])
    write(
        request / "send_summary.json",
        {
            "status": result["status"],
            "response_path": str(responses[0]),
            "route": contract,
            "usage": result.get("usage"),
            "actual_requests": tr.requests,
            "configured_maximum_inflight": concurrency,
            "concurrency_evidence": concurrency_evidence,
            **({"official_files_transfer": file_ref(file_transfer)} if file_transfer.is_file() else {}),
        },
    )
    validate_response(result)
    return responses[0]
