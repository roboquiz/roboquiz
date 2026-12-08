"""Pure task-specific home selection; no ROS or actuator dependencies."""

import copy


def resolve_home_settings(settings, task_id=None):
    """Freeze one task's home, without silently falling back across tasks.

    Empty/absent maps retain the legacy single-home behavior. A populated map
    makes task selection mandatory. The returned settings contain only the
    chosen pose so later configuration or task changes cannot retarget a run.
    """
    result = copy.deepcopy(settings or {})
    homes = result.pop("homePoseByTask", None)
    if not homes:
        return result
    task_id = str(task_id or "").strip()
    if not task_id:
        raise ValueError("按任务配置初始位后，归位请求必须指定 taskId")
    pose = homes.get(task_id)
    if not isinstance(pose, dict):
        raise ValueError(f"尚未配置 {task_id} 的训练初始位，不能复用其他任务初始位")
    if pose.get("taskId") != task_id:
        raise ValueError(f"{task_id} 初始位的来源任务不匹配：{pose.get('taskId')}")
    result["homePose"] = copy.deepcopy(pose)
    result["homeTaskId"] = task_id
    result["homePoseSelection"] = "homePoseByTask"
    return result
