"""Reviewed real-robot model registry, checkpoint discovery and client presets.

Importing this module does not connect to servers or control a robot. Discovery
only lists a bounded set of known training runs; the browser never supplies a
checkpoint path, command or Python interpreter. Filesystem discovery establishes
asset presence, not hardware execution or task success.
"""
from __future__ import annotations

import copy
import datetime
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import subprocess

def _load_site_paths():
    explicit = os.environ.get('ROBOQUIZ_SITE_PATHS') or os.environ.get('ROBOEXAM_SITE_PATHS')
    default_path = Path.home() / '.config/roboquiz/site-paths.json'
    legacy_path = Path.home() / '.config/roboexam/site-paths.json'
    path = Path(explicit).expanduser() if explicit else (default_path if default_path.is_file() or not legacy_path.is_file() else legacy_path)
    try:
        with path.open(encoding='utf-8') as stream:
            paths = json.load(stream)
    except FileNotFoundError:
        if explicit:
            raise
        return {}
    if not isinstance(paths, dict):
        raise ValueError("RoboQuiz site paths must be a JSON object")
    return paths


_SITE_PATHS = _load_site_paths()


def _site_path(key, default):
    value = _SITE_PATHS.get(key, default)
    if not isinstance(value, str) or not PurePosixPath(value).is_absolute() or '..' in PurePosixPath(value).parts:
        raise ValueError(f"RoboQuiz site path {key!r} must be an absolute path without '..'")
    return str(PurePosixPath(value))


SITE_ROOT = _site_path('root', '/opt/roboquiz')
REMOTE_BMK = _site_path('runtimeRoot', SITE_ROOT + '/runtime')
DATA_ROOT = _site_path('dataRoot', SITE_ROOT + '/data')
ENV_ROOT = _site_path('environmentRoot', SITE_ROOT + '/envs')
BASELINE_ASSET_ROOT = _site_path('baselineAssets', SITE_ROOT + '/assets')
SCALE2ACT_ROOT = _site_path('scale2ActRoot', SITE_ROOT + '/scale2act')
LING_DATA_ROOT = DATA_ROOT + '/robomind_real3_20261101'
LING_OVERLAY = _site_path('lingbotOverlay', REMOTE_BMK + '/lingbot-overlay')
LING_PYTHON = _site_path('lingbotPython', ENV_ROOT + '/lingbot/bin/python')

RUNTIME_ROOT = REMOTE_BMK + '/baseline_eval_runtime'
REQUIRED_SOURCE_DIRS = ('tools/pi05_eval_server', 'tools/openwam_eval_server',
                        'tools/xvla_eval_server', 'tools/fastwam_eval_server',
                        'tools/hyvla_eval_server', 'tools/lingbot_eval_audit',
                        'tools/lingbot_eval_server')
CKP_ROOT = _site_path('checkpointRoot', SITE_ROOT + '/checkpoints')
TRAIN_ROOT = _site_path('legacyTrainingRoot', SITE_ROOT + '/legacy-training')
SONGLING_TRAIN_ROOT = _site_path('songlingTrainingRoot', SITE_ROOT + '/training')
POLICY_ROOT = _site_path('policyRoot', SITE_ROOT + '/XPolicyLab/policy')
OPEN_RUN = SONGLING_TRAIN_ROOT + '/openwam_songling3_public_bounded_20261115/2026-11-15_14-46-46'
OPEN_CONTINUE_RUN = SONGLING_TRAIN_ROOT + '/openwam_songling3_continue20000_20261115/2026-11-15_22-59-17'
OPEN_LATEST_RUN = SONGLING_TRAIN_ROOT + '/openwam_songling3_continue100000_20261116/2026-11-16_15-23-18'
OPEN_PREVIOUS_RUN = TRAIN_ROOT + '/openwam_robomind_real3_20261101/2026-11-01_23-07-52'
SCALE2ACT_RUN = SCALE2ACT_ROOT + '/real_abst12892_robomind_sft_8g_20261115/ACWM_S2A_AbsT12892_RoboMIND_SFT7ep_8G_20261115/2026-11-15_18-15-31'
SCALE2ACT_V2_ALL_RUN = SCALE2ACT_ROOT + '/real_abst12892_robomind_sft10ep_8g_20261116/ACWM_S2A_AbsT12892_RoboMIND_SFT10ep_8G_20261116/2026-11-16_14-06-50'
SCALE2ACT_NOPRETRAIN_ALL_RUN = SCALE2ACT_ROOT + '/real_nopretrain_wan22_robomind_sft10ep_16g_20261116/ACWM_S2A_NoPretrain_Wan22_RoboMIND_SFT10ep_4x4G_20261116/2026-11-16_22-37-14'
SCALE2ACT_V2_TOWEL_RUN = SCALE2ACT_ROOT + '/real_v2abst12892_t2_sft20ep_16x1g_backup_20261117/ACWM_S2A_V2AbsT12892_Towel_SFT20ep_16x1G_backup_20261117/2026-11-17_04-43-35'
SCALE2ACT_V2_PUZZLE_RUN = SCALE2ACT_ROOT + '/real_v2abst12892_t3_sft20ep_16x1g_backup_20261117/ACWM_S2A_V2AbsT12892_Puzzle_SFT20ep_16x1G_backup_20261117/2026-11-17_04-26-34'
FAST_RUN = SONGLING_TRAIN_ROOT + '/fastwam_songling3_resume5000_bounded_20261115'
FAST_CONTINUE_RUN = SONGLING_TRAIN_ROOT + '/fastwam_songling3_continue20000_20261115'
FAST_PREVIOUS_RUN = CKP_ROOT + '/fastwam_real_20261029'
CONTINUE_ROOT = _site_path('continuedTrainingRoot', SITE_ROOT + '/experiments')
HY_RUN = CONTINUE_ROOT + '/songling3_hyvla_seed_001500_20261115'
HY_BUTTON_RUN = CONTINUE_ROOT + '/songling3_hyvla_button_only_continue_4000_8000_20261115'
HY_LATEST_BUTTON_RUN = CONTINUE_ROOT + '/songling3_hyvla_button_only_continue_4000_15000_20261116'
HY_RETRY_RUN = CONTINUE_ROOT + '/songling3_hyvla_retry5_20261115'
HY_PREVIOUS_RUN = TRAIN_ROOT + '/hyvla_songling3_20261113'
PI_RUN = SONGLING_TRAIN_ROOT + '/pi05_songling3_20261115'
PI_PREVIOUS_RUN = CKP_ROOT + '/pi05_real_20261029'
XVLA_RUN = CONTINUE_ROOT + '/songling3_xvla_continue_20261115'
XVLA_BUTTON_RUN = CONTINUE_ROOT + '/songling3_xvla_button_only_continue_step4000_registered_20261115'
XVLA_PREVIOUS_RUN = TRAIN_ROOT + '/xvla_songling3_20261113'
XVLA_TRAINING_METADATA = DATA_ROOT + '/robomind_songling3_20261112/xvla_meta/train.json'
XVLA_BUTTON_TRAINING_METADATA = DATA_ROOT + '/robomind_songling3_20261112/button_only_20261115/xvla_meta/train_button_only_registered.json'
LING_RUN = TRAIN_ROOT + '/lingbot_vla_real_20261106_r1'
LING_CUDNN_LIB = _site_path('lingbotCudnnLibrary', ENV_ROOT + '/lingbot/lib/cudnn')

_SPECS = {
    'hyvla': dict(name='HyVLA', actionInterface='eef', port=8853,
        recommended=HY_LATEST_BUTTON_RUN+'/checkpoints/best_011000/model', step=11000,
        # The operator selected the new continuation checkpoint. Keep the
        # previous reviewed candidates as fallbacks, without widening discovery.
        globs=[HY_LATEST_BUTTON_RUN+'/checkpoints/best_011000/model',
               HY_BUTTON_RUN+'/checkpoints/best_004000/model',
               HY_RUN+'/model', HY_RETRY_RUN+'/checkpoints/latest_000500/model',
               HY_PREVIOUS_RUN+'/checkpoints/best_007500/model',
               HY_PREVIOUS_RUN+'/checkpoints/latest_008000/model'],
        python=POLICY_ROOT+'/Hy_Embodied_05_VLA/Hy-Embodied-0.5-VLA/.venv/bin/python',
        source=POLICY_ROOT+'/Hy_Embodied_05_VLA/Hy-Embodied-0.5-VLA',
        status='completed', validation='button-only · T1 按钮专项续训 best step 11000；用户提供 val loss 0.6851306，当前最佳/最终完整权重；真机任务尚未验证',
        frequency=30, scale=12, factor=20, blend=100, initial=400, prefix=None,
        preprocess='raw', history='6 actual RGB frames per camera, spaced20/30 seconds; episode-start padding only'),
    'pi05': dict(name='Pi0.5', actionInterface='joint', port=8849,
        recommended=PI_RUN+'/checkpoints/15000', step=15000,
        globs=[PI_RUN+'/best_checkpoint/*', PI_RUN+'/backup_checkpoints/step_*', PI_RUN+'/checkpoints/*', PI_PREVIOUS_RUN+'/best_checkpoint/*',
               PI_PREVIOUS_RUN+'/checkpoints/*'],
        python=_site_path('pi05Python', ENV_ROOT + '/pi05/bin/python'),
        source=POLICY_ROOT+'/Pi_05/openpi',
        status='completed', validation='Songling3 用户指定最新 step 15000；训练完成，验证集 plateau，val loss 0.0109896；不代表优于 best step 3000，真机任务尚未验证',
        frequency=10, scale=1, factor=5, blend=20, initial=20, prefix=None,
        preprocess='raw', history='single current RGB frame per camera'),
    'fastwam': dict(name='FastWAM', actionInterface='joint', port=8851,
        recommended=FAST_CONTINUE_RUN+'/checkpoints/weights/step_015000.pt', step=15000,
        globs=[FAST_CONTINUE_RUN+'/evaluation_checkpoints/step_008000.pt',
               FAST_CONTINUE_RUN+'/checkpoints/weights/step_*.pt',
               FAST_RUN+'/evaluation_checkpoints/step_005000.pt',
               FAST_RUN+'/checkpoints/weights/step_*.pt',
               FAST_PREVIOUS_RUN+'/checkpoints/weights/step_*.pt'],
        python=POLICY_ROOT+'/FastWAM/FastWAM/.venv/bin/python',
        source=POLICY_ROOT+'/FastWAM/FastWAM',
        status='intermediate', validation='Songling3 continue step 15000；用户提供当前最佳 val loss 0.1541763，训练仍在运行；使用本轮 config/stats/assets，真机任务尚未验证',
        frequency=10, scale=1, factor=5, blend=20, initial=100, prefix=None,
        preprocess='raw', history='single current RGB frame per camera'),
    'openwam': dict(name='OpenWAM', actionInterface='eef', port=8848,
        recommended=OPEN_LATEST_RUN+'/checkpoint_step_16000.safetensors', step=16000,
        globs=[OPEN_LATEST_RUN+'/checkpoint_step_*.safetensors',
               OPEN_CONTINUE_RUN+'/checkpoint_step_*.safetensors',
               OPEN_RUN+'/checkpoint_step_*.safetensors',
               OPEN_PREVIOUS_RUN+'/checkpoint_step_*.safetensors'],
        python=_site_path('openwamPython', ENV_ROOT + '/openwam/bin/python'),
        source=REMOTE_BMK+'/OpenWAM',
        status='intermediate', validation='Songling3 continue100000 本轮最新 step 16000；训练仍在运行，尚无新的 held-out validation；使用本轮训练归一化与 tokenizer，真机任务尚未验证',
        frequency=10, scale=2, factor=10, blend=100, initial=400, prefix=None,
        preprocess='openwam-lshape', history='single current RGB frame per camera'),
    'xvla': dict(name='XVLA', actionInterface='eef', port=8850,
        recommended=XVLA_BUTTON_RUN+'/ckpt-4000', step=4000,
        defaultLabelSuffix=' · 用户指定最新 · 验证回升',
        globs=[XVLA_BUTTON_RUN+'/ckpt-*', XVLA_RUN+'/ckpt-4000', XVLA_PREVIOUS_RUN+'/ckpt-*'],
        python=REMOTE_BMK+'/xvla_eval_runtime_20261113/.venv/bin/python',
        source=POLICY_ROOT+'/X_VLA/xvla',
        status='completed', validation='button-only · T1 按钮专项用户指定最新 step 4000；验证损失回升，不建议作为正式结果主权重；必须使用指定 processor，真机任务尚未验证',
        frequency=7.5, scale=3, factor=20, blend=100, initial=400, prefix=None,
        preprocess='raw', history='single current RGB frame per camera'),
    'lingbot_vla': dict(name='LingBot-VLA', actionInterface='joint', port=8854,
        recommended=LING_RUN+'/checkpoints/global_step_54000/hf_ckpt', step=54000,
        globs=[LING_RUN+'/checkpoints/global_step_*/hf_ckpt'],
        python=LING_PYTHON, source=POLICY_ROOT+'/LingBot_VLA/lingbot_vla',
        status='intermediate', validation='中间权重；推理已验证，夹爪输出曾越界，完整真机任务尚未验证',
        frequency=10, scale=1, factor=5, blend=20, initial=100, prefix=None,
        preprocess='raw', history='single current RGB frame per camera'),
    'scale2act': dict(name='Scale2Act', serverModelId='openwam', actionInterface='eef', port=8855,
        recommended=SCALE2ACT_RUN+'/checkpoint_step_5000.safetensors', step=5000,
        globs=[SCALE2ACT_RUN+'/checkpoint_step_5000.safetensors'],
        python=_site_path('openwamPython', ENV_ROOT + '/openwam/bin/python'), source=REMOTE_BMK+'/OpenWAM',
        status='intermediate', validation='Scale2Act step 5000；独立模型身份与权重，复用 OpenWAM EE20 推理接口；真机任务尚未验证',
        frequency=10, scale=1, factor=5, blend=100, initial=400, prefix=None,
        playback='interpolate',
        preprocess='openwam-lshape', history='single current RGB frame per camera',
        eefIkPositionToleranceM=.01),
    'scale2act_v2_all': dict(name='Scale2Act V2 AbsT · 三任务 · 10轮',
        serverModelId='openwam', actionInterface='eef', port=8856,
        recommended=SCALE2ACT_V2_ALL_RUN+'/checkpoint_step_8330.safetensors', step=8330,
        globs=[SCALE2ACT_V2_ALL_RUN+'/checkpoint_step_8330.safetensors'],
        python=_site_path('openwamPython', ENV_ROOT + '/openwam/bin/python'), source=REMOTE_BMK+'/OpenWAM',
        status='candidate', validation='V2 AbsT12892 · 三任务 SFT 10轮 · step 8330；用户指定独立权重，复用 OpenWAM EE20 推理接口；使用各自训练资产；真机任务效果待评测',
        frequency=10, scale=1, factor=5, blend=100, initial=400, prefix=None,
        playback='interpolate',
        preprocess='openwam-lshape', history='single current RGB frame per camera',
        eefIkPositionToleranceM=.01),
    'scale2act_nopretrain_all': dict(name='Scale2Act No-pretrain Wan2.2 · 三任务 · 10轮',
        serverModelId='openwam', actionInterface='eef', port=8857,
        recommended=SCALE2ACT_NOPRETRAIN_ALL_RUN+'/checkpoint_step_4170.safetensors', step=4170,
        globs=[SCALE2ACT_NOPRETRAIN_ALL_RUN+'/checkpoint_step_4170.safetensors'],
        python=_site_path('openwamPython', ENV_ROOT + '/openwam/bin/python'), source=REMOTE_BMK+'/OpenWAM',
        status='candidate', validation='No-pretrain Wan2.2 · 三任务 SFT 10轮 · step 4170；用户指定独立权重，复用 OpenWAM EE20 推理接口；使用各自训练资产；真机任务效果待评测',
        frequency=10, scale=1, factor=5, blend=100, initial=400, prefix=None,
        playback='interpolate',
        preprocess='openwam-lshape', history='single current RGB frame per camera',
        eefIkPositionToleranceM=.01),
    'scale2act_v2_towel': dict(name='Scale2Act V2 AbsT · T2毛巾 · 20轮',
        serverModelId='openwam', actionInterface='eef', port=8858,
        recommended=SCALE2ACT_V2_TOWEL_RUN+'/checkpoint_step_2760.safetensors', step=2760,
        globs=[SCALE2ACT_V2_TOWEL_RUN+'/checkpoint_step_2760.safetensors'],
        python=_site_path('openwamPython', ENV_ROOT + '/openwam/bin/python'), source=REMOTE_BMK+'/OpenWAM',
        status='candidate', validation='V2 AbsT12892 · T2 毛巾专项 SFT 20轮 · step 2760；用户指定独立权重，复用 OpenWAM EE20 推理接口；使用各自训练资产；真机任务效果待评测',
        frequency=10, scale=1, factor=5, blend=100, initial=400, prefix=None,
        playback='interpolate',
        preprocess='openwam-lshape', history='single current RGB frame per camera',
        eefIkPositionToleranceM=.01),
    'scale2act_v2_puzzle': dict(name='Scale2Act V2 AbsT · T3拼图 · 20轮',
        serverModelId='openwam', actionInterface='eef', port=8859,
        recommended=SCALE2ACT_V2_PUZZLE_RUN+'/checkpoint_step_3060.safetensors', step=3060,
        globs=[SCALE2ACT_V2_PUZZLE_RUN+'/checkpoint_step_3060.safetensors'],
        python=_site_path('openwamPython', ENV_ROOT + '/openwam/bin/python'), source=REMOTE_BMK+'/OpenWAM',
        status='candidate', validation='V2 AbsT12892 · T3 拼图专项 SFT 20轮 · step 3060；用户指定独立权重，复用 OpenWAM EE20 推理接口；使用各自训练资产；真机任务效果待评测',
        frequency=10, scale=1, factor=5, blend=100, initial=400, prefix=None,
        playback='interpolate',
        preprocess='openwam-lshape', history='single current RGB frame per camera',
        eefIkPositionToleranceM=.01),
}

# The four new candidates share an implementation, but never a checkpoint identity
# or service port. Keep the previous groups for historical rollout records.
# This metadata neither starts services nor asserts remote/hardware validation.
CURRENT_EVAL_MODEL_IDS = ('pi05', 'scale2act_v2_all', 'scale2act_nopretrain_all',
                          'scale2act_v2_towel', 'scale2act_v2_puzzle')
EVAL_GROUPS = (
    dict(
        id="songling_group_5",
        label="当前评测 · Pi0.5 + Scale2Act 新4权重",
        status="ready",
        modelIds=CURRENT_EVAL_MODEL_IDS,
        description="保留 Pi0.5；独立选择 V2 AbsT 三任务10轮、No-pretrain Wan2.2 三任务10轮、V2 AbsT T2毛巾20轮或 T3拼图20轮。逐一严格核验 checkpoint；服务部署状态与远端资产须另行确认。",
    ),
    dict(
        id="songling_group_1",
        label="历史第 1 组 · 按钮专项候选",
        status="ready",
        modelIds=("hyvla", "xvla"),
        description="HyVLA best step 11000 与用户指定 XVLA step 4000 均为 button-only 候选；XVLA 验证回升，不建议作为正式结果主权重。",
    ),
    dict(
        id="songling_group_2",
        label="历史第 2 组 · Pi0.5 + FastWAM",
        status="ready",
        modelIds=("pi05", "fastwam"),
        description="保留此前 Pi0.5 Songling3 step 15000 与 FastWAM continue step 15000 配对；当前使用 Pi0.5 + Scale2Act 新4权重组。",
    ),
    dict(
        id="songling_group_3",
        label="历史第 3 组 · OpenWAM + LingBot-VLA",
        status="tuning",
        modelIds=("openwam", "lingbot_vla"),
        description="OpenWAM Songling3 continue100000 本轮 step 16000 已加入，尚无新 held-out validation；LingBot-VLA 仍在微调。",
    ),
    dict(
        id="songling_group_4",
        label="历史第 4 组 · Scale2Act step 5000",
        status="tuning",
        modelIds=("scale2act",),
        description="Scale2Act step 5000 单独选择；复用 OpenWAM 服务实现，严格核验本模型权重。",
    ),
)


def policy_family(model_id):
    """Server implementation identity; never substitutes checkpoint identity."""
    spec = _SPECS[model_id]
    return spec.get('serverModelId', model_id)


def checkpoint_id(model_id, path):
    return model_id + '-' + hashlib.sha256(str(PurePosixPath(path)).encode()).hexdigest()[:16]


def _checkpoint(model_id, path, *, available=None, step=None):
    spec = _SPECS[model_id]
    recommended = path == spec['recommended']
    # Operator-pinned export folders may encode a date after the step number.
    # Keep the reviewed step on discovery/cache refresh instead of parsing that
    # date (e.g. seed_001500_20261115/model) as a new training step.
    if step is None and recommended:
        step = spec['step']
    if step is None and model_id == 'hyvla' and path == HY_RUN + '/model':
        step = 1500  # Preserve the old seed export's step rather than its date.
    if step is None:
        numbers = re.findall(r'\d+', PurePosixPath(path).name if model_id not in ('hyvla','lingbot_vla')
                             else PurePosixPath(path).parent.name)
        step = int(numbers[-1]) if numbers else None
    suffix = spec.get('defaultLabelSuffix', ' · 推荐权重') if recommended else ''
    label = ('step ' + str(step) if step is not None else PurePosixPath(path).name) + suffix
    if ((model_id == 'hyvla' and any(path.startswith(run + '/') for run in (HY_BUTTON_RUN, HY_LATEST_BUTTON_RUN)))
            or (model_id == 'xvla' and path.startswith(XVLA_BUTTON_RUN + '/'))):
        label += ' · button-only · T1 按钮'
    if model_id == 'hyvla' and 'final_' in path: label += ' · final'
    return dict(id=checkpoint_id(model_id, path), label=label, path=path,
                step=step, status=spec['status'], recommended=recommended,
                available=available, validation=spec['validation'] if recommended else '尚未逐个推理验证')


def catalog_snapshot(cache=None):
    """Return reviewed options; preserve supplied cache freshness/presence.

    The orchestrator marks persisted or failed-refresh caches stale. With no
    cache, reviewed checkpoint presence is unknown until a remote preflight.
    """
    output = dict(version=1, source='reviewed-cache', stale=True, updatedAt=None, models=[])
    cached = {m.get('id'): m for m in (cache or {}).get('models', [])}
    for model_id, spec in _SPECS.items():
        cps = [_checkpoint(model_id, spec['recommended'], step=spec['step'])]
        for entry in cached.get(model_id, {}).get('checkpoints', []):
            if _path_allowed(model_id, entry.get('path', '')):
                present=entry.get('available') if entry.get('available') in (True,False,None) else None
                cp=_checkpoint(model_id,entry['path'],available=present)
                cps=[x for x in cps if x['path']!=entry['path']]+[cp]
        output['models'].append(dict(id=model_id, name=spec['name'],
            policyFamily=policy_family(model_id),
            chunkPlayback=spec.get('playback', 'interpolate'),
            actionInterface=spec['actionInterface'], actionDim=20 if spec['actionInterface']=='eef' else 14,
            imagePreprocess=spec['preprocess'], validation=spec['validation'],
            checkpoints=cps, defaultCheckpointId=checkpoint_id(model_id, spec['recommended'])))
    if cache:
        output.update(updatedAt=cache.get('updatedAt'),stale=bool(cache.get('stale',True)),
                      source=cache.get('source','reviewed-cache'))
    return output


def catalog_eval_groups(snapshot):
    """Return the reviewed rollout groups without changing state.

    Each group includes the full catalog model records so a caller can show
    the selected checkpoint and EE/joint contract.  The endpoint is purposely
    read-only: pairing metadata never claims both services are running.
    """
    models = {m.get("id"): copy.deepcopy(m) for m in (snapshot or {}).get("models", [])}
    groups = []
    for spec in EVAL_GROUPS:
        entries = [models[mid] for mid in spec["modelIds"] if mid in models]
        groups.append({
            "id": spec["id"],
            "label": spec["label"],
            "status": spec["status"],
            "modelIds": list(spec["modelIds"]),
            "description": spec["description"],
            "models": entries,
            "complete": len(entries) == len(spec["modelIds"]),
            "catalogStale": bool((snapshot or {}).get("stale", True)),
        })
    return {"groups": groups, "selected": (snapshot or {}).get("selected"),
            "catalogStale": bool((snapshot or {}).get("stale", True))}


def _path_allowed(model_id, path):
    import fnmatch
    if model_id not in _SPECS or not isinstance(path, str) or '..' in PurePosixPath(path).parts:
        return False
    # fnmatch's '*' spans '/', so explicitly require the same path depth too.
    return any(fnmatch.fnmatchcase(path, pattern) and len(PurePosixPath(path).parts)==len(PurePosixPath(pattern).parts)
               for pattern in _SPECS[model_id]['globs'])


def resolve_selection(catalog, model_id, checkpoint_id_value, *, require_available=True):
    if model_id not in _SPECS: raise ValueError('未知 baseline')
    model = next((m for m in catalog.get('models', []) if m.get('id')==model_id), None)
    cp = next((c for c in (model or {}).get('checkpoints', []) if c.get('id')==checkpoint_id_value), None)
    if not cp or not _path_allowed(model_id, cp.get('path', '')):
        raise ValueError('请选择列表中的 checkpoint，或先刷新权重列表')
    if cp['id'] != checkpoint_id(model_id, cp['path']): raise ValueError('checkpoint 标识与路径不一致')
    if require_available and cp.get('available') is False: raise ValueError('该 checkpoint 在服务器上不可用')
    return {'model': copy.deepcopy(model), 'checkpoint': copy.deepcopy(cp)}


def infer_selection(config, catalog=None):
    """Recognize legacy selected paths, including OpenWAM's run directory."""
    catalog = catalog or catalog_snapshot()
    settings = config.get('a800', {}); path = str(settings.get('checkpoint', '')).rstrip('/')
    for model in catalog['models']:
        for cp in model['checkpoints']:
            if path == cp['path'] or (policy_family(model['id'])=='openwam' and path==str(PurePosixPath(cp['path']).parent)
                                      and cp['recommended']):
                return {'modelId': model['id'], 'checkpointId': cp['id']}
    return {'modelId': None, 'checkpointId': None}


_MANAGED_FLAGS = {'--uri','--instruction','--prompt','--execution-horizon','--action-interface',
    '--control-frequency','--chunk-playback','--chunk-interp-factor','--chunk-blend-steps',
    '--eef-command-mode','--eef-ik-max-position-error-m','--playback-time-scale','--chunk-execution-steps',
    '--chunk-initial-blend-steps','--image-preprocess'}


def eef_ik_position_tolerance(config, model_id):
    """Resolve an explicit operator override for one EEF baseline, in metres."""
    overrides = config.get('client', {}).get('eefIkPositionToleranceMByModel', {})
    if not isinstance(overrides, dict):
        raise ValueError('eefIkPositionToleranceMByModel 必须是对象')
    for key, value in overrides.items():
        if key not in _SPECS or _SPECS[key]['actionInterface'] != 'eef':
            raise ValueError('EE IK 容差只能配置到 EEF 模型')
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError('EE IK 位置容差必须是有限正数，单位米')
    return float(overrides.get(model_id, _SPECS[model_id].get('eefIkPositionToleranceM', .005)))


def selection_patch(config, selection):
    model_id=selection['model']['id']; cp=selection['checkpoint']; spec=_SPECS[model_id]
    playback = spec.get('playback', 'interpolate')
    if not _path_allowed(model_id,cp['path']): raise ValueError('checkpoint 不属于此模型')
    client=copy.deepcopy(config.get('client',{})); old=client.get('arguments',[])
    if not isinstance(old,list): raise ValueError('Client arguments 必须为列表')
    retained=[]; i=0
    while i<len(old):
        arg=str(old[i]); key=arg.split('=',1)[0]
        if key in _MANAGED_FLAGS:
            i += 1 if '=' in arg else 2
        else: retained.append(arg); i+=1
    args=['--uri','{server_url}','--instruction','{instruction}','--execution-horizon','{episode_horizon}',
        '--action-interface',spec['actionInterface'],'--control-frequency',str(spec['frequency']),
        '--chunk-playback',playback,'--chunk-interp-factor',str(spec['factor']),
        '--chunk-blend-steps',str(spec['blend']),'--chunk-initial-blend-steps',str(spec['initial']),
        '--playback-time-scale',str(spec['scale']),'--image-preprocess',spec['preprocess']]
    if spec['prefix'] is not None: args += ['--chunk-execution-steps',str(spec['prefix'])]
    position_tolerance = eef_ik_position_tolerance(config, model_id)
    if spec['actionInterface']=='eef':
        args += ['--eef-command-mode','joint-ik',
                 '--eef-ik-max-position-error-m',format(position_tolerance, '.12g')]
    client['arguments']=args+retained
    local_repo=Path(__file__).resolve().parents[2]
    client['script']=str(local_repo/'tools/agilex_eval_client/run.py')
    client['workdir']=str(local_repo)
    profile=client.setdefault('profile',{})
    profile.update(actionInterface=spec['actionInterface'],controlFrequencyHz=str(spec['frequency']),
        cameraHistory=spec['history'], imagePreprocessing=spec['preprocess'],
        actionChunkRule=f"{spec['name']} reviewed real-data contract; " +
            (f"execute first {spec['prefix']} then reobserve" if spec['prefix'] else 'execute full chunk then reobserve')
            + ('; original waypoints only; no software interpolation or boundary blending' if playback == 'waypoints' else ''),
        actionPlayback=(('eef_joint_ik_waypoints' if spec['actionInterface']=='eef' else 'joint_waypoints')
                        if playback == 'waypoints' else
                        ('eef_joint_ik_piper_interp' if spec['actionInterface']=='eef' else 'piper_interp')),
        interpolationFactor=str(spec['factor']),boundaryBlendSubsteps=str(spec['blend']),
        initialBoundaryBlendSubsteps=str(spec['initial']),playbackTimeScale=str(spec['scale']),
        chunkExecutionSteps=str(spec['prefix'] or 'full'),
        commandPublishFrequencyHz=str(spec['factor']*spec['frequency']/spec['scale']),
        modelWaypointDtSec=str(1/spec['frequency']),commandInterface='joint',
        gripperInterpolation='none; zero-order hold until original model waypoints',
        modelId=model_id,checkpointId=cp['id'],policyInferenceUsed='true')
    # Explicitly clear the EEF-only value when selecting a joint policy.
    profile['eefIkMaxPositionErrorM'] = (format(position_tolerance, '.12g')
                                        if spec['actionInterface']=='eef' else '')
    override = model_id in client.get('eefIkPositionToleranceMByModel', {})
    profile['safetyThreshold']='Current Piper SDK joint/gripper bounds and live driver feedback/fault checks; '+(
        f'EEF20 per-arm-base poses through bounded Piper IK, {position_tolerance * 1000:g}mm/3deg residual caps'
        + ('; temporary operator position-tolerance override' if override else '')
        if spec['actionInterface']=='eef' else 'joint14 radians and absolute gripper metres; raw model corrections recorded')
    # Neither task horizons nor home/motor/base settings are changed here.
    settings=copy.deepcopy(config.get('a800',{}))
    device_by_model = settings.get('deviceByModel', {})
    if not isinstance(device_by_model, dict):
        raise ValueError('a800.deviceByModel 必须是模型到 cuda:N 的对象')
    if model_id in device_by_model:
        device = device_by_model[model_id]
        if not isinstance(device, str) or not re.fullmatch(r'cuda:\d+', device):
            raise ValueError('模型 GPU 必须为 cuda:N')
        settings['device'] = device
    # Connecting an already running, identity-verified service is a connection
    # preference. Do not revoke it when selecting another model or checkpoint.
    settings.setdefault('allowExternalServer', False)
    settings.update(modelId=model_id,checkpointId=cp['id'],checkpoint=cp['path'],
        remoteRepo=RUNTIME_ROOT+'/'+model_id,remotePort=spec['port'],localPort=spec['port']+10000)
    return {'a800':settings,'client':client}


_CHECK_SCRIPT = r'''
import glob,json,os,pathlib,struct
def check_file(path):
 p=pathlib.Path(path)
 if not p.is_file() or p.stat().st_size<=0:return False
 if p.suffix=='.safetensors':
  try:
   with p.open('rb') as f:
    n=struct.unpack('<Q',f.read(8))[0]
    if not 0<n<32*1024*1024:return False
    header=json.loads(f.read(n))
   end=max([x['data_offsets'][1] for k,x in header.items() if k!='__metadata__'] or [0])
   return 8+n+end==p.stat().st_size
  except (ValueError,KeyError,TypeError,OSError,struct.error):return False
 return True
def valid(model,path):
 p=pathlib.Path(path)
 if model=='pi05':return p.is_dir() and (p/'params').is_dir() and (p/'assets').is_dir()
 if model in ('hyvla','xvla'):
  needed=['model.safetensors','config.json']+(['norm_stats.pkl','tokenizer_config.json'] if model=='hyvla' else [])
  return p.is_dir() and all(check_file(p/n) for n in needed)
 if model=='lingbot_vla':
  try:
   index=json.loads((p/'model.safetensors.index.json').read_text())['weight_map']
   shards=set(index.values())
   return check_file(p/'config.json') and bool(shards) and all('/' not in n and check_file(p/n) for n in shards)
  except (ValueError,KeyError,TypeError,OSError):return False
 return check_file(p)
'''


def discovery_script():
    specs={k:{'globs':v['globs'],'recommended':v['recommended']} for k,v in _SPECS.items()}
    return _CHECK_SCRIPT+'\nspecs='+repr(specs)+r'''
rows={}
for model,spec in specs.items():
 candidates={spec['recommended']}
 for pattern in spec['globs']:
  for i,path in enumerate(glob.iglob(pattern)):
   if len(candidates)>=256:break
   candidates.add(path)
 rows[model]=[{'path':p,'available':valid(model,p)} for p in sorted(candidates) if valid(model,p) or p==spec['recommended']]
print(json.dumps(rows))
'''


def _ssh(settings):
    target=str(settings.get('sshTarget',''))
    if not re.fullmatch(r'[A-Za-z0-9_.-]+@[A-Za-z0-9_.:-]+',target):raise ValueError('SSH 地址无效')
    port=int(settings.get('sshPort',22))
    if not 1<=port<=65535:raise ValueError('SSH 端口无效')
    command=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','-p',str(port)]
    if settings.get('identityFile'):command+=['-i',str(Path(settings['identityFile']).expanduser())]
    return command+[target,'python3 -']


def discover_remote_catalog(settings, runner=subprocess.run):
    result=runner(_ssh(settings),input=discovery_script(),capture_output=True,text=True,timeout=30,check=False)
    if result.returncode:raise RuntimeError('读取 A800 checkpoint 列表失败：'+(result.stderr or result.stdout)[-2000:])
    try: rows=json.loads(result.stdout)
    except (TypeError,ValueError) as exc:raise RuntimeError('A800 返回的 checkpoint 列表无效') from exc
    output=catalog_snapshot();output.update(source='remote',stale=False,
        updatedAt=datetime.datetime.now(datetime.timezone.utc).isoformat())
    for model in output['models']:
        model_id=model['id'];entries=rows.get(model_id,[])
        if not isinstance(entries,list) or len(entries)>257:raise RuntimeError('checkpoint 列表过长或无效')
        cps=[]
        for row in entries:
            if not _path_allowed(model_id,row.get('path','')):raise RuntimeError('服务器返回了范围外 checkpoint')
            cps.append(_checkpoint(model_id,row['path'],available=bool(row.get('available'))))
        model['checkpoints']=sorted(cps,key=lambda c:(not c['recommended'],-(c['step'] or 0),c['path']))
    return output


def fastwam_training_run(checkpoint=None):
    """Keep each reviewed FastWAM weight paired with its training assets."""
    checkpoint = checkpoint or _SPECS['fastwam']['recommended']
    if not _path_allowed('fastwam', checkpoint):
        raise ValueError('checkpoint 不属于 FastWAM 已审核训练目录')
    for run in (FAST_CONTINUE_RUN, FAST_RUN, FAST_PREVIOUS_RUN):
        if checkpoint.startswith(run + '/'):
            return run
    raise ValueError('FastWAM checkpoint 缺少训练资产来源')


def pi05_asset_id(checkpoint=None):
    """Select checkpoint-local normalization under the actual training ID."""
    checkpoint = checkpoint or _SPECS['pi05']['recommended']
    if not _path_allowed('pi05', checkpoint):
        raise ValueError('checkpoint 不属于 Pi0.5 已审核训练目录')
    return 'robomind_songling3' if checkpoint.startswith(PI_RUN + '/') else 'robomind_real3_train1500'


def xvla_training_metadata(checkpoint=None):
    """Select the actual training metadata for the reviewed checkpoint run."""
    checkpoint = checkpoint or _SPECS['xvla']['recommended']
    if not _path_allowed('xvla', checkpoint):
        raise ValueError('checkpoint 不属于 XVLA 已审核训练目录')
    if checkpoint.startswith(XVLA_BUTTON_RUN + '/'):
        return XVLA_BUTTON_TRAINING_METADATA
    # The older Songling runs share train.json; the button-only continuation
    # explicitly declares its own registered 500-episode T1 metadata above.
    return XVLA_TRAINING_METADATA


def xvla_processor_path(checkpoint=None):
    """Use the operator-specified complete processor for Songling continuations."""
    checkpoint = checkpoint or _SPECS['xvla']['recommended']
    if not _path_allowed('xvla', checkpoint):
        raise ValueError('checkpoint 不属于 XVLA 已审核训练目录')
    if checkpoint.startswith(XVLA_BUTTON_RUN + '/') or checkpoint.startswith(XVLA_RUN + '/'):
        return XVLA_RUN + '/ckpt-4000_processor_complete_20261115'
    return BASELINE_ASSET_ROOT + '/xvla'


def runtime_assets(model_id, checkpoint=None):
    spec=_SPECS[model_id]; assets=[(spec['python'],'executable'),(spec['source'],'directory')]
    family=policy_family(model_id)
    source_file={'pi05':'src/openpi/training/robomind_real_dataset.py',
        'fastwam':'src/fastwam/datasets/lerobot/robomind_v3_dataset.py',
        'hyvla':'hy_vla/__init__.py','xvla':'models/modeling_xvla.py',
        'openwam':'openwam/deploy/server.py','lingbot_vla':'lingbotvla/models/vla/pi0/modeling_lingbot_vla.py'}[family]
    assets.append((spec['source']+'/'+source_file,'file'))
    if model_id=='fastwam':
        run = fastwam_training_run(checkpoint)
        assets += [(run+'/config.yaml','file'),(run+'/dataset_stats.json','file'),
            (run+'/assets/vae_full_state.pt','file'),(run+'/text_embeds','directory'),
            (CKP_ROOT+'/pretrained/fastwam','directory'),
            (REMOTE_BMK+'/all_models_audit_20261114/runtime/deps/websockets','directory')]
    if model_id=='pi05':
        checkpoint = checkpoint or spec['recommended']
        assets.append((checkpoint+'/assets/'+pi05_asset_id(checkpoint)+'/norm_stats.json','file'))
    if model_id=='hyvla':assets += [(REMOTE_BMK+'/all_models_audit_20261114/hyvla_extra_deps/websockets','directory')]
    if model_id=='xvla':assets += [(xvla_processor_path(checkpoint),'directory'),
        (xvla_training_metadata(checkpoint),'file')]
    if family=='openwam':
        checkpoint = checkpoint or spec['recommended']
        checkpoint_dir = str(PurePosixPath(checkpoint).parent)
        assets += [(REMOTE_BMK+'/openwam_eval_runtime_20261112/.deployment/original_process.json','file'),
                   (checkpoint_dir+'/config.yaml','file'),
                   (checkpoint_dir+'/normalization_stats.npy','file'),
                   (checkpoint_dir+'/tokenizer','directory')]
    if model_id=='lingbot_vla':assets += [
        (BASELINE_ASSET_ROOT + '/qwen25_vl_3b','directory'),
        (LING_DATA_ROOT + '/lingbot_vla_norm_stats.json','file'),
        (LING_RUN+'/lingbotvla_cli.yaml','file'),
        (REMOTE_BMK+'/all_models_audit_20261114/ling_overlay/lerobot','directory'),
        (LING_CUDNN_LIB+'/libcudnn.so.9','file'),
        (LING_CUDNN_LIB+'/libcudnn_graph.so.9','file')]
    return assets


def remote_preflight_script(selection):
    model_id=selection['model']['id'];cp=selection['checkpoint']['path']
    if not _path_allowed(model_id,cp):raise ValueError('checkpoint 不属于此模型')
    return _CHECK_SCRIPT+'\nmodel='+repr(model_id)+'\ncheckpoint='+repr(cp)+'\nassets='+repr(runtime_assets(model_id, cp))+r'''
errors=[]
if not valid(model,checkpoint):errors.append('checkpoint missing/incomplete: '+checkpoint)
for path,kind in assets:
 p=pathlib.Path(path)
 ok=(p.is_file() and os.access(p,os.X_OK)) if kind=='executable' else p.is_dir() if kind=='directory' else p.is_file()
 if not ok:errors.append(kind+' unavailable: '+path)
print(json.dumps({'ok':not errors,'modelId':model,'checkpoint':checkpoint,'errors':errors}))
raise SystemExit(1 if errors else 0)
'''


def launcher_files():
    """Text files to stage under RUNTIME_ROOT; model IDs are fixed literals."""
    result={}
    for model_id in _SPECS:
        result[model_id+'/scripts/deploy.sh']=(
            '#!/usr/bin/env bash\nset -euo pipefail\n'
            'task_baseline_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"\n'
            'exec /usr/bin/python3 "$task_baseline_root/runtime/tools/songling_eval_orchestrator/baseline_launch.py" '
            '--runtime-root "$task_baseline_root/runtime" --model-id '+shlex.quote(model_id)+' "$@"\n')
    return result
