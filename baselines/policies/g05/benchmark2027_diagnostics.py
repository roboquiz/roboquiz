"""Local, training-population diagnostics; no simulator, optimizer or new loss."""
from __future__ import annotations

import datetime
import json
import math
from pathlib import Path

from benchmark2027_resume import capture_rng_state, restore_rng_state
from utils.train_eval import PeriodicEvaluator


EE20_PARTS = {
    "left_ee_pose": 9, "left_gripper": 1,
    "right_ee_pose": 9, "right_gripper": 1, "lower_body": 7,
}


JOINT14_PARTS = {
    "left_arm": 6, "left_arm_padding": 3, "left_gripper": 1,
    "right_arm": 6, "right_arm_padding": 3, "right_gripper": 1, "lower_body": 7,
}


class ValidActionPeriodicEvaluator(PeriodicEvaluator):
    """Retain native FM forward/inference, isolate mode/RNG and label the scope."""

    def evaluate(self, model, accelerator, step, eval_batch=None):
        rng = capture_rng_state()
        was_training = model.training
        try:
            model.eval()
            result = super().evaluate(model, accelerator, step, eval_batch=eval_batch)
        finally:
            model.train(was_training)
            restore_rng_state(rng)
        renamed = {}
        for key, value in result.items():
            if "ar_" in key or "cot_" in key or "predicted_parts_ratio" in key:
                continue  # Unavailable AR/CoT outputs are not FM diagnostics.
            if key == "_eval_time_sec":
                renamed[key] = value
            elif key.startswith("eval/action/"):
                renamed["train_diagnostic/" + key[len("eval/action/"):]] = value
            else:
                renamed["train_diagnostic/" + key] = value
        count = renamed.get("train_diagnostic/meta/valid_action_cells", 0)
        renamed["train_diagnostic/meta/no_valid_actions"] = float(count == 0)
        return renamed


# Historical import retained for qualification scripts.
EE20PeriodicEvaluator = ValidActionPeriodicEvaluator


def write_local_metrics(output_dir, step, metrics, *, is_main_process, epoch=None):
    """Input train scalars/eval metrics have already been reduced over ranks."""
    if not is_main_process:
        return
    from g05.utils.data.data_utils import to_json_serializable
    out = Path(output_dir) / "metrics" / "train_metrics.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = to_json_serializable(metrics)
    nonfinite = {}
    def clean(value, key=""):
        if isinstance(value, float) and not math.isfinite(value):
            nonfinite[key] = repr(value)
            return None
        if isinstance(value, dict):
            return {k: clean(v, f"{key}/{k}") for k, v in value.items()}
        if isinstance(value, list):
            return [clean(v, f"{key}/{i}") for i, v in enumerate(value)]
        return value
    payload = clean(payload)
    record = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "optimizer_step": int(step), "epoch": epoch,
        "scope": "training_population",
        "loss_scope": "last_microbatch_global_rank_mean",
        "coordinate_accuracy_threshold_normalized": 1 / 256,
        "simulation_rollout_executed": False, "simulation_success_rate": None,
        "nonfinite_metrics": nonfinite,
        "metrics": payload,
    }
    with out.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, allow_nan=False) + "\n")
