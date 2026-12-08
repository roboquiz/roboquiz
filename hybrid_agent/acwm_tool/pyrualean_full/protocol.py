"""Formal behavior freeze and literal-code validation before test requests."""
import argparse,hashlib,json,subprocess,time
from pathlib import Path
from .config import PYRUA_LEAN_ROOT,ROOT,RUN,CONDITIONS,LIMITS,THINKING_MODE,TORCH_OVERLAY,EXEC_PREFIX

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def verify_frozen():
    if (RUN/'formal_hold.json').exists():raise RuntimeError('Formal evaluation held pending final-configuration interaction validation')
    p=RUN/'protocol_frozen.json'
    if not p.exists():raise RuntimeError('No formal protocol freeze')
    frozen=json.loads(p.read_text())
    for path,digest in frozen['file_sha256'].items():
        if sha(path)!=digest:raise RuntimeError('Frozen experiment input changed: '+path)
    return frozen

def main():
    p=argparse.ArgumentParser();p.add_argument('--development-progress',type=Path,required=True);args=p.parse_args()
    if (RUN/'formal_hold.json').exists():raise RuntimeError('Formal hold: historical development counts are not a qualification gate')
    progress=json.loads(args.development_progress.read_text())
    schedule=json.loads((RUN/'schedule.json').read_text());development=[a for a in schedule if a['split']=='development']
    if progress['status']!='COMPLETE_PHASE' or set(progress['accepted'])!={a['assignment_id'] for a in development}:
        raise RuntimeError('All fifteen development full episodes required before formal freeze')
    for a in development:
        out=RUN/'episodes'/progress['accepted'][a['assignment_id']]
        r=json.loads((out/'episode_result.json').read_text())
        if not r['full_episode'] or r['short_smoke'] or r['status'] not in ('COMPLETE_EPISODE','EPISODE_TIMEOUT'):
            raise RuntimeError('Missing full-episode development disposition')
    q=json.loads((RUN/'qualification/real_multiwindow.json').read_text())
    if q['status']!='PASS':raise RuntimeError('Real multiwindow qualification has not passed')
    # Assess contact-related command tracking before exposing held-out cases.
    # This deliberately remains separate from online policy success rates.
    from .calibration import ensure_control_assessment
    ensure_control_assessment()
    from .resources import check_budget
    remaining=LIMITS['gpu_seconds']-check_budget('development')['total']
    if remaining<60*1800+1200:raise RuntimeError('Contact qualification leaves insufficient formal GPU/cleanup reserve')
    files=[RUN/'sample_manifest.json',RUN/'schedule.json',RUN/'goal_manifest.json',RUN/'weights_verified.json',
        RUN/'qualification/model_overlay_v4_verified.json',RUN/'qualification/model_overlay_v4_ready.json',
        RUN/'qualification/dependency_closure_v4.json',RUN/'qualification/real_multiwindow.json',
        RUN/'qualification/tracking_contact_assessment.json']
    for parent in [ROOT/'pyrualean_full',ROOT/'pyrualean_acwm',PYRUA_LEAN_ROOT/'src/pyrualean']:
        files.extend(sorted(parent.rglob('*.py')))
    hashes={str(f):sha(f) for f in files}
    frozen=dict(schema='pyrualean.full.formal_protocol.v1',frozen_unix=time.time(),
        root_commit=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
        conditions=CONDITIONS,limits=LIMITS,thinking_mode=THINKING_MODE,model_overlay=str(TORCH_OVERLAY),
        development_progress=str(args.development_progress),development_results=progress['accepted'],
        main_comparison=['none','h128','h256','h384'],native_reference='native',
        candidate_count=3,future_samples_per_action=1,window_seeds=[0,1,2],denoising_steps=25,
        full_plan_controls=96,rate_hz=25,max_execute_prefix=EXEC_PREFIX,displayed_times_per_review=4,
        intervention_selection='first actual h384 synthetic selection with a grip-followup or move z<=0.86; otherwise first synthetic selection explicitly marked noninteraction',
        interventions=['proper_replay','proper_replay_repeat','current_pixels','cyclic_misbound','terminal_only'],
        engineering_failure_policy='Preserve all attempts. Diagnose and boundedly repair infrastructure; after behavior-affecting formal repair, version protocol and rerun affected complete paired block. No strategy or timeout retries to select a success.',
        success='Original native terminal evaluator; planner never receives verdict. Report end-to-end and native-verdict coverage; unavailable verdict remains null.',
        file_sha256=hashes)
    with (RUN/'protocol_frozen.json').open('x') as f:f.write(json.dumps(frozen,indent=2)+'\n')
    verify_frozen();print('FROZEN',len(hashes),'files')

if __name__=='__main__':main()
