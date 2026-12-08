"""Explicit capabilities; an unknown task never falls back to stack_bowls."""
METRICS = {
 "A1": {"reader": None, "unit": "video"},
 "A2": {"reader": None, "unit": "video"},
 "A5": {"reader": None, "unit": "video"},
 "A3": {"reader": "A3", "unit": "set"},
 "A4": {"reader": "A4", "unit": "future_triple"},
 "A6": {"reader": "A6", "unit": "video"},
 "B2": {"reader": ["flow", "mask"], "unit": "window"}
}
def task_status(spec, task, metric):
    if task not in spec["tasks"]: return "UNSUPPORTED_TASK"
    if metric not in spec["metrics"] or metric not in METRICS: return "NOT_REGISTERED"
    if spec["tasks"][task]["capabilities"].get("rgb_time") not in ("available", "verify_per_episode"):
        return "INELIGIBLE_INPUT"
    return "REGISTERED"
