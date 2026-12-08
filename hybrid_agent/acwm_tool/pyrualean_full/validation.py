"""Record comparison policy; engineering checks alone never unlock formal evaluation."""
from .config import EXEC_PREFIX,LIMITS
from .plans import HORIZON,JOINT_STEP_RAD
from .selection import TIE_RULE


def policy_contract(*,reasoning_effort='low',episode_profile=None,condition=None):
    result=dict(schema='full_episode_score_only_v2',candidates=3,
        vlm_output='candidate_id, score, image-grounded evidence for each A/B/C; no chosen ID',
        harness_selection=TIE_RULE,execution_prefix_max=EXEC_PREFIX,
        stop_at_operation_boundaries=True,plan_controls=HORIZON,control_hz=25,
        maximum_joint_increment_rad=JOINT_STEP_RAD,python_cells=LIMITS['cell_turns'],
        model_generations=LIMITS['episode_requests'],wall_seconds_including_boot=LIMITS['episode_wall_seconds'],
        model_max_output_tokens=8192,reasoning_effort=reasoning_effort,
        context='same last-three-assistant summary; first/recent real images; active preview pinned; force score tool on active review',
        success='native post-episode verdict; baseline success is not a qualification requirement',
        nominal_tracking='measured FK frame <=1mm/0.5deg; observed command tracking >5mm/0.5deg requires fresh real reanchor; >3cm/3deg stops slice',
        method_conclusion='requires valid full episodes and literal-image/execution interventions; no count-only or smoke completion',
        heldout_formal_unlock=False)
    if episode_profile is not None and episode_profile['name'] != 'legacy_compact_v2':
        p=episode_profile
        result.update(schema='upstream_aligned_score_only_v3',episode_profile=p['name'],
            python_cells=p['python_cells'],model_generations=p['episode_requests'],
            wall_seconds=p['wall_seconds'],wall_seconds_including_boot=None,
            wall_includes_boot=p['wall_includes_boot'],model_max_output_tokens=p['max_tokens'],
            nudges=p['nudges'],context='full native history; no image or assistant-turn pruning; ACWM active review requires score tool',
            native_prompt=p['prompt'],images=p['images'],feedback=p['feedback'])
        if condition=='native':
            for key in ('candidates','vlm_output','harness_selection','execution_prefix_max','stop_at_operation_boundaries',
                        'plan_controls','maximum_joint_increment_rad','nominal_tracking'):
                result.pop(key,None)
            result.update(schema='upstream_native_online_v1',context='full native prompt and history; python and finish only',
                motion_interface='original native robo primitives; no candidate review or execution slicing')
    return result
