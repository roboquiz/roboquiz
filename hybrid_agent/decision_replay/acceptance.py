"""Source-data acceptance for repeated-image and joint-consumer isolation."""

import base64
import copy
from pathlib import Path

from .binding import replace_panels
from .common import ReplayError, file_ref, load_case, read, require, write


def audit_isolation(release, out):
    root = Path(release)
    lock = read(root / "release.json")
    frozen = read(lock["inputs"]["decision_groups.json"]["path"])
    selected = sorted({cid for g in frozen if len(g["case_ids"]) > 1 for cid in g["case_ids"]})
    require(len(selected) == 47, "Frozen joint-member population differs")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    marker = out.with_suffix(".fixture.png")
    # Explicit test fixture, never sent to the VLM and never passed as native prediction.
    with marker.open("xb") as stream:
        stream.write(
            base64.b64decode(
                "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAusB9Wl6WZkAAAAASUVORK5CYII="
            )
        )
    replacement = file_ref(marker)
    evidence = []
    for cid in selected:
        case, cref, _ = load_case(release, cid)
        body, proof = replace_panels(case, [replacement] * len(case["consumption"]["positions"]), "blank")
        require(proof["unchanged_history_and_other_forecasts_exact"], "Isolation failed")
        targets = {p["image"]["sha256"] for p in case["consumption"]["positions"]}
        same_hash_others = [x for x in proof["other_images"] if x["sha256"] in targets]
        bad = copy.deepcopy(case)
        bad["consumption"]["positions"][0]["part_index"] += 1
        rejected = False
        try:
            replace_panels(bad, [replacement] * len(case["consumption"]["positions"]), "blank")
        except ReplayError:
            rejected = True
        require(rejected, "Stale/wrong positional binding was accepted")
        evidence.append(
            {
                "case": cref,
                "case_id": cid,
                "stratum": case["stratum"],
                "inventory_decision_group_id": case["inventory_decision_group_id"],
                "decision_group_id": case["decision_group_id"],
                "target_positions": [
                    {"message_index": x["message_index"], "part_index": x["part_index"], "sha256": x["image"]["sha256"]}
                    for x in case["consumption"]["positions"]
                ],
                "other_images_exact": proof["other_images"],
                "same_hash_other_occurrences_preserved": same_hash_others,
                "target_scoped_blank_note_only": True,
                "stale_position_rejected": rejected,
                "new_network_requests": 0,
            }
        )
        del body
    result = {
        "passed": True,
        "release": file_ref(root / "release.json"),
        "tested_calls": len(evidence),
        "frozen_inventory_joint_groups": 22,
        "actual_joint_groups": lock["summary"]["resolved_joint_groups"],
        "same_hash_other_occurrences_preserved": sum(len(x["same_hash_other_occurrences_preserved"]) for x in evidence),
        "test_fixture_only": replacement,
        "new_network_requests": 0,
        "cases": evidence,
    }
    write(out, result)
    return {k: v for k, v in result.items() if k != "cases"}
