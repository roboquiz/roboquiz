"""Instruction-dependent process rules require the exact sealed v2 contract."""

import copy
import hashlib

import pytest

from agentbench.instructions import load_table, model_instruction
from agentbench.native16.instruction_contract import (
    TABLE_SHA256,
    TABLE_VERSION,
    verify_instruction,
)
from agentbench.native16.protocol import load_catalogue


TASKS = [task["task"] for task in load_catalogue()["tasks"]]


def objects_for(task):
    if task == "arrange_largest_number":
        return {
            f"digit_{index}": {"category": "number", "category_idx": index}
            for index in range(4)
        }
    if task == "classify_objects_by_language":
        return {
            f"cat{index}_0": {"category": category, "category_idx": 0}
            for index, category in enumerate(("fruit", "toy", "tool"))
        }
    if task in {"pack_objects_into_box", "store_tools_in_toolbox"}:
        order = load_table()["tasks"][task]["registered_order"]
        return {label: {"category": label, "category_idx": 0} for label in order}
    if task == "play_stacking_toy":
        return {
            f"block_{category}_{index}": {
                "category": "stackingblocks",
                "category_idx": category,
            }
            for category, count in enumerate((4, 3, 2, 1))
            for index in range(count)
        }
    return {}


def contract(task="pack_objects_into_box", *, objects=None):
    objects = objects_for(task) if objects is None else objects
    table = load_table()
    entry = table["tasks"][task]
    model = model_instruction(task, objects, table)
    original = model["text"] if entry["rule"] == "category_baskets" else entry["native"]
    receipt = {
        "schema": "agentbench.instruction-normalization.v2",
        "episode_id": "sealed-episode",
        "task_name": task,
        "first_native_step_id": 0,
        "table_version": TABLE_VERSION,
        "table_sha256": TABLE_SHA256,
        "native_source_sha256": entry["source_sha256"],
        "rule": entry["rule"],
        "original_instruction": original,
        "original_instruction_sha256": hashlib.sha256(original.encode()).hexdigest(),
        "model_instruction": model["text"],
        "model_instruction_sha256": hashlib.sha256(model["text"].encode()).hexdigest(),
        "parameters": model["parameters"],
        "changed": original != model["text"],
    }
    result = {
        "episode_id": receipt["episode_id"],
        "task_name": task,
        "instruction": {
            "registered": True,
            "model_facing": model["text"],
            "native": original,
            **{
                key: copy.deepcopy(receipt[key])
                for key in (
                    "changed",
                    "rule",
                    "parameters",
                    "table_version",
                    "table_sha256",
                )
            },
        },
    }
    return result, receipt, objects


@pytest.mark.parametrize("task", TASKS)
def test_all_sixteen_instruction_contracts_pass_with_real_initial_categories(task):
    result, receipt, objects = contract(task)
    assert verify_instruction(result, receipt, task, objects) == []


@pytest.mark.parametrize("task", TASKS)
def test_bound_receipt_can_be_checked_without_reconstructing_the_scene(task):
    result, receipt, _ = contract(task)
    assert verify_instruction(result, receipt, task) == []


@pytest.mark.parametrize("receipt", [None, [], "legacy text"])
def test_missing_receipt_is_unknown_and_never_assumed_to_be_free_order(receipt):
    result, _, _ = contract()
    assert verify_instruction(result, receipt, "pack_objects_into_box") == [
        "instruction_normalization_receipt_missing"
    ]


@pytest.mark.parametrize(
    "field,value",
    [
        ("schema", "agentbench.instruction-normalization.v1"),
        ("episode_id", "another-episode"),
        ("task_name", "store_tools_in_toolbox"),
        ("first_native_step_id", False),
        ("first_native_step_id", 1),
        ("table_version", "task-instructions-v1"),
        ("table_sha256", "0" * 64),
        ("native_source_sha256", "0" * 64),
        ("rule", "native"),
        ("model_instruction_sha256", "0" * 64),
        ("original_instruction_sha256", "0" * 64),
        ("changed", 1),
    ],
)
def test_receipt_identity_version_and_checksums_cannot_be_silent_drift(field, value):
    result, receipt, objects = contract()
    receipt[field] = value
    assert verify_instruction(result, receipt, "pack_objects_into_box", objects)


@pytest.mark.parametrize("registered", [False, None, 1])
def test_result_must_explicitly_identify_a_registered_instruction(registered):
    result, receipt, _ = contract()
    result["instruction"]["registered"] = registered
    assert verify_instruction(result, receipt, "pack_objects_into_box") == [
        "instruction_not_registered_v2"
    ]


@pytest.mark.parametrize(
    "field", ["model_facing", "native", "parameters", "table_sha256"]
)
def test_result_and_receipt_are_bound_as_one_original_instruction(field):
    result, receipt, _ = contract()
    result["instruction"][field] = "mismatching result value"
    assert "instruction_result_receipt_binding_mismatch" in verify_instruction(
        result, receipt, "pack_objects_into_box"
    )


def test_even_self_consistent_legacy_text_cannot_claim_the_v2_table():
    result, receipt, objects = contract()
    legacy = receipt["original_instruction"]
    receipt["model_instruction"] = result["instruction"]["model_facing"] = legacy
    receipt["model_instruction_sha256"] = hashlib.sha256(legacy.encode()).hexdigest()
    receipt["changed"] = result["instruction"]["changed"] = False
    assert "instruction_registered_text_or_parameters_mismatch" in verify_instruction(
        result, receipt, "pack_objects_into_box", objects
    )


def test_self_consistent_changed_order_is_not_the_v2_order():
    result, receipt, objects = contract()
    order = list(reversed(receipt["parameters"]["registered_order"]))
    receipt["parameters"]["registered_order"] = order
    result["instruction"]["parameters"]["registered_order"] = order
    assert "instruction_registered_text_or_parameters_mismatch" in verify_instruction(
        result, receipt, "pack_objects_into_box", objects
    )


def test_initial_digit_count_independently_checks_the_sealed_render_parameters():
    result, receipt, objects = contract("arrange_largest_number")
    objects["digit_4"] = {"category": "number", "category_idx": 4}
    assert "instruction_registered_text_or_parameters_mismatch" in verify_instruction(
        result, receipt, "arrange_largest_number", objects
    )


def test_initial_tool_membership_is_not_replaced_with_a_receipt_claim():
    result, receipt, objects = contract("store_tools_in_toolbox")
    del objects["hammer"]
    assert (
        "instruction_registered_layout_or_native_text_mismatch"
        in verify_instruction(result, receipt, "store_tools_in_toolbox", objects)
    )


def test_initial_toy_shape_groups_are_independently_bound():
    result, receipt, objects = contract("play_stacking_toy")
    for value in objects.values():
        value["category_idx"] = (value["category_idx"] + 1) % 4
    assert "instruction_registered_text_or_parameters_mismatch" in verify_instruction(
        result, receipt, "play_stacking_toy", objects
    )


def test_initial_category_instruction_is_bound_to_the_actual_category_groups():
    result, receipt, objects = contract("classify_objects_by_language")
    objects["cat0_0"]["category"] = "different-category"
    assert (
        "instruction_registered_layout_or_native_text_mismatch"
        in verify_instruction(result, receipt, "classify_objects_by_language", objects)
    )


def test_incompatible_current_table_cannot_reinterpret_a_frozen_receipt(
    monkeypatch, tmp_path
):
    import agentbench.native16.instruction_contract as subject

    result, receipt, _ = contract()
    changed = tmp_path / "table.json"
    changed.write_text('{"schema":"agentbench.task-instructions.v2"}')
    monkeypatch.setattr(subject, "TABLE_PATH", changed)
    assert verify_instruction(result, receipt, "pack_objects_into_box") == [
        "instruction_current_table_not_supported"
    ]


def test_malformed_metadata_is_a_qualification_failure_not_an_exception():
    result, receipt, _ = contract()
    assert verify_instruction(result, receipt, "pack_objects_into_box", {"shoe": None})
