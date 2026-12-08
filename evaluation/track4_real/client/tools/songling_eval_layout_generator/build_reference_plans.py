#!/usr/bin/env python3
"""Build T1/T3 23-rollout reference plans from extracted initial frames."""

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np


TASK_LAYOUT_MAP = {
    "T1": [
        "L1", "L2", "L3", "L4", "L5",
        "L1", "L1", "L1", "L1", "L1",
        "L1", "L1", "L1", "L1", "L1",
        "L1", "L1", "L1", "L1", "L1",
        "L1", "L1", "L1",
    ],
    "T3": [
        "L1", "L2", "L3", "L4", "L5",
        "L1", "L1", "L1", "L1", "L1",
        "L1", "L2", "L3", "L4", "L5",
        "L1", "L2", "L3", "L4", "L5",
        "L1", "L1", "L1",
    ],
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def task_from_manifest(data):
    task_id = str(data.get("taskId", "")).strip()
    if task_id:
        return task_id
    inferred = {
        str(training_id).split("_", 1)[0]
        for training_id in data.get("ids", {})
        if "_" in str(training_id)
    }
    return inferred.pop() if len(inferred) == 1 else ""


def find_manifest(reference_root, task_id):
    matches = []
    for path in reference_root.glob("*/all_episodes_manifest.json"):
        data = read_json(path)
        if task_from_manifest(data) == task_id:
            matches.append((path, data))
    if len(matches) != 1:
        raise RuntimeError(
            f"{task_id} 需要且只能有一个全量初始帧 manifest，当前找到 {len(matches)} 个"
        )
    return matches[0]


def t1_screen_is_unlit(image):
    height, width = image.shape[:2]
    screen = image[: int(height * 0.34), int(width * 0.3) : int(width * 0.7)]
    hsv = cv2.cvtColor(screen, cv2.COLOR_BGR2HSV)
    saturated_bright = (hsv[:, :, 1] > 110) & (hsv[:, :, 2] > 90)
    return float(np.mean(saturated_bright)) < 0.08


def representative_record(manifest_path, training_id, records):
    candidates = []
    unfiltered = []
    for record in records:
        image_path = (manifest_path.parent / str(record["image"])).resolve()
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            continue
        thumbnail = cv2.resize(image, (80, 45), interpolation=cv2.INTER_AREA)
        item = (record, cv2.cvtColor(thumbnail, cv2.COLOR_BGR2LAB))
        unfiltered.append(item)
        if not training_id.startswith("T1_") or t1_screen_is_unlit(image):
            candidates.append(item)
    if not unfiltered:
        raise RuntimeError(f"{manifest_path.parent} 没有可读取的初始帧")
    filtered = training_id.startswith("T1_") and bool(candidates)
    candidates = candidates or unfiltered
    samples = np.stack([item[1] for item in candidates]).astype(np.float32)
    median = np.median(samples, axis=0)
    scores = np.mean(np.abs(samples - median), axis=(1, 2, 3))
    index = int(np.argmin(scores))
    method = "closest_to_per_pixel_median_lab_80x45"
    if filtered:
        method += "_after_unlit_screen_filter"
    return candidates[index][0], float(scores[index]), method


def flattened_rollouts(catalog, task):
    result = []
    for taxonomy in catalog["taxonomy"]:
        entries = task["categories"].get(taxonomy["key"], [])
        if len(entries) != int(taxonomy["count"]):
            raise RuntimeError(
                f"{task['id']} {taxonomy['key']} 数量应为 {taxonomy['count']}，实际 {len(entries)}"
            )
        result.extend(entries)
    if len(result) != 23:
        raise RuntimeError(f"{task['id']} rollout 数量不是 23")
    return result


def build_plan(reference_root, catalog, task, force):
    task_id = task["id"]
    manifest_path, manifest = find_manifest(reference_root, task_id)
    groups = manifest.get("ids", {})
    expected_ids = [f"{task_id}_ID{index}" for index in range(1, 6)]
    if sorted(groups) != expected_ids:
        raise RuntimeError(
            f"{task_id} training IDs 不完整：期望 {expected_ids}，实际 {sorted(groups)}"
        )

    output_dir = reference_root / f"{task_id}_eval_23"
    plan_path = output_dir / "layout_plan.json"
    if plan_path.exists() and not force:
        raise RuntimeError(f"{plan_path} 已存在；确认后使用 --force 覆盖")
    output_dir.mkdir(parents=True, exist_ok=True)

    layouts = {}
    selected = {}
    for index, training_id in enumerate(expected_ids, 1):
        record, score, selection_method = representative_record(
            manifest_path, training_id, groups[training_id]
        )
        source_path = (manifest_path.parent / str(record["image"])).resolve()
        platform_id = str(record.get("platformEpisodeId", "unknown"))
        episode_index = int(record["episodeIndex"])
        filename = (
            f"L{index}_{training_id}_ep{episode_index:03d}_pid{platform_id}"
            f"{source_path.suffix.lower()}"
        )
        shutil.copy2(source_path, output_dir / filename)
        source = dict(record)
        source["selectionMethod"] = selection_method
        source["selectionScore"] = round(score, 6)
        layouts[f"L{index}"] = {
            "trainingId": training_id,
            "image": filename,
            "note": f"{training_id} 全量初始帧的中位代表图",
            "source": source,
        }
        selected[training_id] = episode_index

    rollout_definitions = flattened_rollouts(catalog, task)
    layout_map = TASK_LAYOUT_MAP[task_id]
    rollouts = []
    for number, (definition, base_layout) in enumerate(
        zip(rollout_definitions, layout_map), 1
    ):
        rollouts.append(
            {
                "rollout": number,
                "code": definition["code"],
                "baseLayout": base_layout,
                "setting": definition["setting"],
                "prompt": definition["prompt"],
                **({"physicalCondition": definition["physicalCondition"]}
                   if "physicalCondition" in definition else {}),
            }
        )

    plan = {
        "schemaVersion": 2,
        "taskId": task_id,
        "evaluationSet": f"{task_id.lower()}_eval_23_v1",
        "savedLayoutSlots": 23,
        "uniqueFlatGeometries": 5,
        "uniqueRecoveryStates": 3,
        "modelExecutionCount": 69,
        "fairnessRule": (
            "All compared models replay the same saved target for each rollout; "
            "only model order rotates. OOD conditions reuse declared base geometry."
        ),
        "requiredMaterials": task.get("requiredMaterials", []),
        "resetChecklist": task.get("taskResetChecklist", []),
        "layouts": layouts,
        "rollouts": rollouts,
    }
    write_json(plan_path, plan)
    return plan_path, selected


def enrich_existing_plans(reference_root, catalog):
    tasks = {task["id"]: task for task in catalog["tasks"]}
    changed = []
    for plan_path in reference_root.glob("*/layout_plan.json"):
        plan = read_json(plan_path)
        task = tasks.get(str(plan.get("taskId", "")))
        if not task:
            continue
        definitions = flattened_rollouts(catalog, task)
        by_number = {
            int(item["rollout"]): item
            for item in plan.get("rollouts", [])
            if isinstance(item, dict) and "rollout" in item
        }
        if len(by_number) != 23:
            continue
        plan["requiredMaterials"] = task.get("requiredMaterials", [])
        plan["resetChecklist"] = task.get("taskResetChecklist", [])
        for number, definition in enumerate(definitions, 1):
            by_number[number]["prompt"] = definition["prompt"]
            # Keep every rollout's setting synchronized with the task catalog,
            # including lighting-only visual OOD revisions.
            by_number[number]["setting"] = definition["setting"]
            # A physical-condition revision must also replace the old scene
            # instructions. Updating only the prompt would leave saved plans
            # telling the operator to change camera pitch instead of desk height.
            if "physicalCondition" in definition:
                by_number[number]["physicalCondition"] = definition["physicalCondition"]
            else:
                by_number[number].pop("physicalCondition", None)
        plan["schemaVersion"] = max(int(plan.get("schemaVersion", 1)), 2)
        plan["rollouts"] = [by_number[number] for number in range(1, 24)]
        write_json(plan_path, plan)
        changed.append(plan_path)
    return changed


def main():
    default_catalog = (
        Path(__file__).resolve().parent.parent
        / "songling_eval_orchestrator"
        / "tasks.json"
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reference-dir",
        default=str(Path.home() / "songling_eval_reference_frames"),
    )
    parser.add_argument("--task-catalog", default=str(default_catalog))
    parser.add_argument("--tasks", nargs="+", choices=sorted(TASK_LAYOUT_MAP), default=["T1", "T3"])
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    reference_root = Path(args.reference_dir).expanduser().resolve()
    catalog = read_json(Path(args.task_catalog).expanduser().resolve())
    tasks = {task["id"]: task for task in catalog["tasks"]}
    for task_id in args.tasks:
        plan_path, selected = build_plan(
            reference_root, catalog, tasks[task_id], args.force
        )
        print(f"{task_id}: {plan_path}")
        print(
            "  representatives: "
            + ", ".join(f"{key}=ep{value}" for key, value in selected.items())
        )
    changed = enrich_existing_plans(reference_root, catalog)
    print(f"Enriched {len(changed)} plan(s) with prompts and reset materials.")


if __name__ == "__main__":
    main()
