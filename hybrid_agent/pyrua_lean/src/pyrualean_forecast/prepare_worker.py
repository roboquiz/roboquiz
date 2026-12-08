"""Freeze a resource request; the fixed schedule, not worker arguments, owns cases."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

from .accounting import RUN,write_once,infra_root
from .worker import schedule_path

JOB=Path('./runs/jobs')
PRIOR_JOB=Path('./runs/jobs')
SOURCE=Path(__file__).resolve().parents[2]


def main():
    p=argparse.ArgumentParser();p.add_argument('--name',required=True);a=p.parse_args()
    admission=Path(os.environ.get('PYRUALEAN_ADMISSION',str(RUN/'batch_admission.json'))).resolve(strict=True)
    if admission.parent!=RUN.resolve(strict=True) or not admission.name.startswith('batch_admission'):
        raise RuntimeError('Unexpected admission path')
    admitted=json.loads(admission.read_text())
    if not admitted.get('passed'):raise RuntimeError('No admission')
    uuid=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
    if '\n' in uuid or not uuid.startswith('GPU-'):raise RuntimeError('Exactly one allocated GPU required')
    base=json.loads((PRIOR_JOB/'native_ds_dev_cover_ID1_C_01.request.json').read_text())
    pool=json.loads((JOB/(a.name+'.pool.json')).read_text())
    parent_limit=int(pool.get('runtime_limit_s',15000))
    # Qualified parent runtimes: 9000-17400 s historically; raised to 50400 s (14 h) for batch 06 (user authorization 2026-11-08 ~02:50
    # Beijing: 115 evaluation24 ID cases on bmk central 3 slots + one AIHC pod 3 slots, Ark inflight fixed at 6); pool_slot still
    # refuses a claim when fewer than 7530 s remain before the parent deadline or the hard deadline.
    # 2026-11-08 16:10 Beijing: the deadline moves with the B/C need (accounting.DEADLINE); parents may run up to 48 h.
    if not 9000<=parent_limit<=172800:raise ValueError('Unqualified pool parent runtime')
    d={k:v for k,v in base.items() if k not in ['input_files','input_hashes','source','runtime','command']}
    d.update(job_id=a.name,attempt_id=a.name,task_name='native_deepseek_optional_A800_sim_pool_v4',
        allowed_gpu_uuids=[uuid],gpu_affinity=[uuid],scene_id='fixed20_remaining_ID_BC',failure_type='formal_remaining_pairs_lingbot_pool_v4',
        output_dir=str(RUN/'worker_batches'/a.name),job_log_dir=str(JOB/a.name),
        cache_dir=str(Path('./runs/caches')/a.name),
        working_directory=str(SOURCE),runtime_limit_s=parent_limit,created_unix_seconds=time.time(),split='test')
    INFRA=infra_root()
    d['environment']['PYTHONPATH']=str(SOURCE/'src')+':'+str(INFRA)
    d['environment']['PYRUALEAN_INFRA_ROOT']=str(INFRA)
    d['environment']['PYRUALEAN_SIMULATOR_CACHE']=d['cache_dir']
    d['environment']['PYRUALEAN_PARENT_DEADLINE_UNIX']=str(time.time()+parent_limit)
    d['pool_contract']=dict(profile='native_online_A800_independent_sim_pool_v4',
        role=pool['role'],maximum_slots=pool['maximum_slots'],one_parent_lease=True,independent_num_envs=1)
    schedule=schedule_path()
    d['environment']['PYRUALEAN_SCHEDULE']=str(schedule)
    d['environment']['PYRUALEAN_ADMISSION']=str(admission)
    for key in ('PYRUALEAN_AGENT','PYRUALEAN_OPENAI_PROXY'):
        if key in os.environ:d['environment'][key]=os.environ[key]
    d['environment']['PYRUALEAN_AGENT_ROUTE']=str(pool.get('agent_route','gateway'))   # v14.3: per-parent DeepSeek route (gateway | ark)
    d['command']=['python3','-u','-m','pyrualean_forecast.sim_pool','--name',a.name]
    paths=sorted((SOURCE/'src/pyrualean').rglob('*.py'))+sorted((SOURCE/'src/pyrualean_forecast').glob('*.py'))
    paths += sorted((SOURCE/'src/pyrualean/knowledge').glob('*.md'))
    paths += sorted((SOURCE/'integrations/xpolicylab/PyRUA_Lean').glob('*.py'))
    paths += sorted((SOURCE/'integrations/xpolicylab/PyRUA_Lean').glob('*.yml'))
    infra=INFRA/'pyrualean_full'
    paths += [infra/x for x in ('dataset_inputs.py','dataset_new7.py','dataset_pose.py','dataset_conveyor.py',
                               'dataset_pack.py','dataset_pour.py','dataset_press_admission.py','config.py',
                               'a800_runtime.py','leased_entry.py','acwm_server.py','acwm_backends.py','acwm_api.py')]
    paths += list((RUN/'configs').glob('*.json'))+[schedule,admission,JOB/(a.name+'.pool.json'),Path('/etc/vulkan/icd.d/nvidia_icd.json')]
    old=Path('./runs/jobs')
    paths += [old/'aihc_device_view.py',old/'aihc_process_scan_v3.py']
    if os.environ.get('PYRUALEAN_AGENT')=='gpt-6.1-sol':
        paths += [infra/x for x in ('openai_transport.py','credential_pool.py','history.py','visual_memory.py','transport.py')]
    # The scheduler binds canonical paths as well as bytes. Scheduler mounts shared workspace
    # through a symlink, unlike bmk; resolve every input before freezing it.
    paths=[x.resolve(strict=True) for x in paths]
    files=[dict(path=str(x),sha256=hashlib.sha256(x.read_bytes()).hexdigest(),byte_size=x.stat().st_size) for x in paths]
    commit=subprocess.check_output(['git','-C',str(SOURCE),'rev-parse','HEAD'],text=True).strip()
    if admitted.get('source_commit')!=commit:raise RuntimeError('Admission/source version mismatch')
    if subprocess.check_output(['git','-C',str(SOURCE),'status','--porcelain'],text=True).strip():raise RuntimeError('Dirty frozen source')
    version=dict(commit=commit,files_sha256=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest(),dirty=False)
    d.update(source=version,runtime=version,input_files=files,input_hashes={str(schedule):hashlib.sha256(schedule.read_bytes()).hexdigest()})
    write_once(JOB/(a.name+'.request.json'),d)
    print(JOB/(a.name+'.request.json'),flush=True)


if __name__=='__main__':main()
