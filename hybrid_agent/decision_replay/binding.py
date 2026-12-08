"""Bind an occurrence by tool-call ID AND filename, never by image hash alone."""

import base64
import copy
import json
from pathlib import Path
import re

from .common import ReplayError, digest, file_ref, object_sha, read, require, verify, write

PANEL = re.compile(r"^cam_(?:head|left_wrist|right_wrist)_SYNTHETIC_(?:zoom_)?(f\d+)\.png$")
DELIVERY = re.compile(r"^Images returned by tool call (\S+) \((.*?)\);", re.S)


def positions(body, call):
    """Return exact JSON positions; also reject historical rather than initial consumption."""
    cid = call["policy_cell"]["call_id"]
    tools = [i for i, m in enumerate(body["messages"]) if m.get("role") == "tool" and m.get("tool_call_id") == cid]
    require(len(tools) == 1, "Target tool result absent or repeated")
    require(
        not any(m.get("role") == "assistant" for m in body["messages"][tools[0] + 1 :]),
        "Target forecast is historical in this request",
    )
    found = []
    for mi, message in enumerate(body["messages"]):
        parts = message.get("content")
        if not isinstance(parts, list):
            continue
        images = [(pi, part) for pi, part in enumerate(parts) if part.get("type") == "image_ref"]
        for ti, part in enumerate(parts):
            match = DELIVERY.match(part.get("text", ""))
            if not match or match[1] != cid:
                continue
            names = match[2].split(", ")
            require(len(names) == len(images), "Image filename/position cardinality mismatch")
            for name, (pi, image) in zip(names, images):
                target = PANEL.match(name)
                if target and target[1] == call["forecast_id"]:
                    found.append(
                        {
                            "message_index": mi,
                            "part_index": pi,
                            "description_part_index": ti,
                            "filename": name,
                            "image": image,
                            "part_sha256": object_sha(image),
                            "description_sha256": object_sha(part),
                            "tool_call_id": cid,
                        }
                    )
    require(bool(found), "No labelled panels for this forecast/tool call")
    require(
        [x["image"]["sha256"] for x in found] == call["panel_sha256"],
        "Labelled panels disagree with forecast SHA/order",
    )
    return found


def resolve_consumer(call):
    original = call["successful_consumer"]
    first = Path(original["request"]["path"])
    try:
        loc = positions(read(first)["request"], call)
        return original, loc, None
    except ReplayError as exc:
        reason = str(exc)
    # Bounded source-only repair: find the first successful response following this exact tool call.
    for path in sorted(first.parent.glob("request_*.json"), key=lambda p: int(p.stem.split("_")[-1])):
        response = path.with_name(path.name.replace("request_", "response_", 1))
        if not response.exists() or read(response).get("status") != 200:
            continue
        archived = read(path)
        try:
            loc = positions(archived["request"], call)
        except ReplayError:
            continue
        resp = read(response)
        actual = {
            "request": file_ref(path),
            "response": file_ref(response),
            "request_id": archived["id"],
            "body_sha256": archived["request_sha256"],
            "model": archived["request"]["model"],
            "route": resp.get("route"),
            "response_status": 200,
            "decision_group_id": call["identity"] + "__request_" + str(archived["id"]),
        }
        correction = {
            "reason": reason,
            "inventory_consumer": original,
            "resolved_consumer": actual,
            "method": "exact tool_call_id + forecast-labelled ordered panel positions + no intervening assistant",
        }
        return actual, loc, correction
    raise ReplayError("No exact successful initial consumer found; frozen candidate retained")


def wire(value):
    if isinstance(value, dict):
        if value.get("type") == "image_ref":
            verify(value)
            return {
                "type": "image_url",
                "image_url": {
                    "url": "data:image/png;base64," + base64.b64encode(Path(value["path"]).read_bytes()).decode()
                },
            }
        return {k: wire(v) for k, v in value.items()}
    if isinstance(value, list):
        return [wire(v) for v in value]
    return value


def wire_sha(body):
    return digest(json.dumps(wire(body), ensure_ascii=False).encode())


def replace_panels(case, panel_refs, condition, visibility_notice=""):
    binding = case["consumption"]
    require(binding.get("qualified") is True, "Request binding not qualified")
    verify(binding["consumer"]["request"])
    archived = read(binding["consumer"]["request"]["path"])
    source = archived["request"]
    loc = positions(source, case["source_call"])
    require(loc == binding["positions"], "Request positions changed after release")
    require(len(loc) == len(panel_refs), "Replacement panel count mismatch")
    body = copy.deepcopy(source)
    modifications = []
    for position, ref in zip(loc, panel_refs):
        verify(ref)
        mi, pi = position["message_index"], position["part_index"]
        replacement = {"type": "image_ref", **ref}
        body["messages"][mi]["content"][pi] = replacement
        modifications.append({**position, "replacement": replacement})
    # Keep shared descriptions and every other forecast byte-for-byte; only append a target-scoped note.
    notes = []
    if condition in ("blank", "blank_head", "gt_head", "irasim_head") or visibility_notice:
        for mi in sorted({p["message_index"] for p in loc}):
            ti = next(p["description_part_index"] for p in loc if p["message_index"] == mi)
            suffix = (f" For forecast {case['forecast_id']} only: " + visibility_notice) if visibility_notice else ""
            if condition.endswith("_head"):
                suffix += (
                    f" For forecast {case['forecast_id']} only: this reply provides future visual evidence "
                    "for the head camera only; wrist-camera future tiles are unavailable placeholders."
                    " The REAL +0.00s tiles remain unchanged real observations."
                )
            if condition in ("blank", "blank_head"):
                suffix += (
                    f" For forecast {case['forecast_id']} only: future visual evidence is unavailable; "
                    "blank future tiles carry no predicted observation."
                    " The REAL +0.00s tile is the unchanged real observation."
                )
            body["messages"][mi]["content"][ti]["text"] += suffix
            notes.append({"message_index": mi, "part_index": ti, "appended_text": suffix})
    restored = copy.deepcopy(body)
    for pos in loc:
        mi, pi = pos["message_index"], pos["part_index"]
        restored["messages"][mi]["content"][pi] = source["messages"][mi]["content"][pi]
    for note in notes:
        mi, pi = note["message_index"], note["part_index"]
        old = source["messages"][mi]["content"][pi]["text"]
        require(
            body["messages"][mi]["content"][pi]["text"] == old + note["appended_text"], "Non-target description changed"
        )
        restored["messages"][mi]["content"][pi] = source["messages"][mi]["content"][pi]
    require(restored == source, "Non-target request content changed")
    target_positions = {(p["message_index"], p["part_index"]) for p in loc}
    preserved = []
    for mi, m in enumerate(source["messages"]):
        if not isinstance(m.get("content"), list):
            continue
        for pi, p in enumerate(m["content"]):
            if p.get("type") == "image_ref" and (mi, pi) not in target_positions:
                require(body["messages"][mi]["content"][pi] == p, "Non-target image changed")
                preserved.append({"message_index": mi, "part_index": pi, "sha256": p["sha256"]})
    return body, {
        "case_id": case["case_id"],
        "forecast_id": case["forecast_id"],
        "condition": condition,
        "decision_group_id": case["decision_group_id"],
        "modifications": modifications,
        "target_description_additions": notes,
        "other_images": preserved,
        "unchanged_history_and_other_forecasts_exact": True,
        "source_request": binding["consumer"]["request"],
        "source_body_sha256": archived["request_sha256"],
    }


def prepare_request(case, panels, condition, out, model=None):
    refs = [file_ref(Path(panels) / f"{i}.png") for i in range(len(case["consumption"]["positions"]))]
    visibility = Path(panels) / "delivery_protocol.json"
    notice = read(visibility)["notice"] if visibility.exists() else ""
    body, proof = replace_panels(case, refs, condition, visibility_notice=notice)
    if visibility.exists():
        proof["visibility_protocol"] = file_ref(visibility)
    require(
        wire_sha(read(case["consumption"]["consumer"]["request"]["path"])["request"]) == proof["source_body_sha256"],
        "Source wire body no longer matches its archive",
    )
    if model:
        proof["model_alias_change"] = {"before": body["model"], "after": model}
        body["model"] = model
    proof["prepared_body_sha256"] = wire_sha(body)
    proof["model"] = body["model"]
    write(Path(out) / "prepared_request.json", body)
    write(Path(out) / "preparation.json", proof)
    return proof
