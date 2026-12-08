"""Fixed Songling evaluation groups (informational scheduling metadata)."""
from __future__ import annotations

try:
    from .model_catalog import catalog_eval_groups, catalog_snapshot
except ImportError:
    from model_catalog import catalog_eval_groups, catalog_snapshot


def _current_evaluation_group():
    """Share the current group's exact identities with the reviewed catalog."""
    group = catalog_eval_groups(catalog_snapshot())["groups"][0]
    models = []
    for model in group["models"]:
        checkpoint = next(cp for cp in model["checkpoints"]
                          if cp["id"] == model["defaultCheckpointId"])
        models.append({
            "modelId": model["id"], "name": model["name"],
            "checkpointHint": checkpoint["label"],
            "checkpointPath": checkpoint["path"],
            "interface": model["actionInterface"], "role": checkpoint["validation"],
        })
    return {"id": group["id"], "name": group["label"], "status": group["status"],
            "description": group["description"], "models": tuple(models)}


EVALUATION_GROUPS = (
    _current_evaluation_group(),
    {
        "id": "pyrua_lean_bc",
        "name": "PyRUA-Lean · B / C v7 · Agilex bridge",
        "status": "ready",
        "description": "B 关闭 ACWM，C v7 启用 robo.forecast。两种 setting 共用 DeepSeek VLM，通过 PyRUA Agilex bridge 接入实时 EEF20→Piper IK；网页启动、录制、停止与 package 流程已接通。",
        "models": (
            {"modelId": "pyrua_b", "name": "PyRUA-Lean B · without ACWM", "checkpointHint": "DeepSeek deepseek-flash · v0", "interface": "pyrua", "role": "在线 VLM，关闭 ACWM；bridge dry-run 与保持目标发布已验证"},
            {"modelId": "pyrua_c", "name": "PyRUA-Lean C v7 · with ACWM", "checkpointHint": "LingBot-VA 50K · forecast v7", "interface": "pyrua", "role": "在线 VLM，启用 robo.forecast；bridge dry-run 与保持目标发布已验证"},
        ),
    },
    {
        "id": "songling_group_1", "name": "历史第 1 组 · HyVLA + XVLA · 按钮专项候选", "status": "ready",
        "description": "button-only · T1 按钮专项微调；只更新候选，此列表不自动启动服务。",
        "models": (
            {"modelId": "hyvla", "name": "HyVLA", "checkpointHint": "best step 11000 · button-only · T1 按钮",
             "checkpointPath": "/mnt/world_foundational/datasets/UniEmbodied-Bench/experiments/songling3_hyvla_button_only_continue_4000_15000_20261116/checkpoints/best_011000/model", "interface": "eef", "role": "用户提供最佳/最终完整权重；val loss 0.6851306，真机任务尚未验证"},
            {"modelId": "xvla", "name": "XVLA", "checkpointHint": "step 4000 · 用户指定最新 · button-only",
             "checkpointPath": "/mnt/world_foundational/datasets/UniEmbodied-Bench/experiments/songling3_xvla_button_only_continue_step4000_registered_20261115/ckpt-4000", "interface": "eef", "role": "验证回升，不建议作为正式结果主权重；须使用指定 processor"},
        ),
    },
    {
        "id": "songling_group_2", "name": "历史第 2 组 · Pi0.5 + FastWAM", "status": "ready",
        "description": "保留此前 Songling3 评测配对与权重记录；当前使用 Pi0.5 + Scale2Act 新4权重组。",
        "models": (
            {"modelId": "pi05", "name": "Pi0.5", "checkpointHint": "Songling3 最新 step 15000",
             "checkpointPath": "/mnt/world_foundational/datasets/UniEmbodied-Bench/training/pi05_songling3_20261115/checkpoints/15000", "interface": "joint", "role": "训练已完成；验证 plateau，val loss 0.0109896；真机任务尚未验证"},
            {"modelId": "fastwam", "name": "FastWAM", "checkpointHint": "continue step 15000 · 当前最佳候选",
             "checkpointPath": "/mnt/world_foundational/datasets/UniEmbodied-Bench/training/fastwam_songling3_continue20000_20261115/checkpoints/weights/step_015000.pt", "interface": "joint", "role": "用户提供当前最佳 val loss 0.1541763；训练仍在运行，真机任务尚未验证"},
        ),
    },
    {
        "id": "songling_group_3", "name": "历史第 3 组 · OpenWAM + LingBot-VLA", "status": "tuning",
        "description": "OpenWAM Songling3 continue100000 本轮 step 16000 已更新，尚无新 held-out validation；LingBot-VLA 仍在微调。",
        "models": (
            {"modelId": "openwam", "name": "OpenWAM", "checkpointHint": "Songling3 continue100000 本轮 step 16000",
             "checkpointPath": "/mnt/world_foundational/datasets/UniEmbodied-Bench/training/openwam_songling3_continue100000_20261116/2026-11-16_15-23-18/checkpoint_step_16000.safetensors",
             "interface": "eef", "role": "训练仍在运行；暂无新 held-out validation，真机任务尚未验证"},
            {"modelId": "lingbot_vla", "name": "LingBot-VLA", "checkpointHint": "待微调完成", "interface": "joint", "role": "待更新"},
        ),
    },
    {
        "id": "songling_group_4", "name": "历史第 4 组 · Scale2Act step 5000", "status": "tuning",
        "description": "Scale2Act 独立选择，复用 OpenWAM EE20 服务实现；本列表不自动启动服务。",
        "models": (
            {"modelId": "scale2act", "name": "Scale2Act", "checkpointHint": "step 5000 · EE20",
             "checkpointPath": "/media/damoxing/ckp/openwam/real_abst12892_robomind_sft_8g_20261115/ACWM_S2A_AbsT12892_RoboMIND_SFT7ep_8G_20261115/2026-11-15_18-15-31/checkpoint_step_5000.safetensors",
             "interface": "eef", "role": "用户指定新 baseline；完整真机任务尚未验证"},
        ),
    },
)


def evaluation_groups():
    return [{**group, "models": [dict(model) for model in group["models"]]} for group in EVALUATION_GROUPS]
