"""CPU-only full parent bootstrap with explicit process/network/GPU fixtures."""
import json
import os
import sys
import time

import pytest
from pyrualean_forecast import sim_pool


@pytest.mark.parametrize('role',['bmk_central','aihc_remote'])
@pytest.mark.parametrize('condition',['B','C'])
def test_parent_initialization_reaches_a_registered_slot_without_real_GPU_or_API(tmp_path,monkeypatch,role,condition):
    job=tmp_path/'job';job.mkdir();run=tmp_path/'run';run.mkdir();(run/'receipts').mkdir()
    name='OFFLINE_PARENT_FIXTURE';schedule=tmp_path/'formal_schedule.json';schedule.write_text(json.dumps({'units':[dict(identity='OFFLINE_UNIT',condition=condition)]}))
    (run/'receipts/OFFLINE_UNIT.json').write_text(json.dumps(dict(strategy_complete=True)))
    server=tmp_path/'server.json';server.write_text(json.dumps({'python':'OFFLINE_NOT_AN_EXECUTABLE'}))
    (tmp_path/(name+'.pool.json')).write_text(json.dumps(dict(role=role,maximum_slots=2,
        client_config='OFFLINE_CLIENT',server_config=str(server))))
    monkeypatch.setattr(sim_pool,'JOB',tmp_path);monkeypatch.setattr(sim_pool,'RUN',run)
    monkeypatch.setattr(sim_pool,'DEADLINE',time.time()+20000)
    monkeypatch.setattr(sim_pool,'check_budget',lambda *a:None)
    monkeypatch.setenv('BENCHMARK_GPU_LEASE_ID','OFFLINE_FIXTURE_LEASE')
    monkeypatch.setenv('BENCHMARK_GPU_UUID','OFFLINE_FIXTURE_GPU')
    monkeypatch.setenv('BENCHMARK_JOB_LOG_DIR',str(job))
    monkeypatch.setenv('PYRUALEAN_PARENT_DEADLINE_UNIX',str(time.time()+15000))
    monkeypatch.setenv('PYRUALEAN_SCHEDULE',str(schedule))
    monkeypatch.setattr(sys,'argv',['sim_pool','--name',name])
    class Client:
        def __init__(self,*a):pass
        def health(self):return dict(model_id='OFFLINE_FIXTURE')
    monkeypatch.setattr(sim_pool,'ACWMClient',Client)
    commands=[]
    class Process:
        def __init__(self,command,**kwargs):
            commands.append(command);self.pid=os.getpid()
            self.returncode=None if 'pyrualean_forecast.shared_model' in command else 0
        def poll(self):return self.returncode
        def terminate(self):self.returncode=0
        def wait(self,**kwargs):return self.returncode
    monkeypatch.setattr(sim_pool.subprocess,'Popen',Process)
    monkeypatch.setattr(sim_pool.subprocess,'check_output',lambda *a,**k:'OFFLINE_FIXTURE_GPU,81920,10000,0')
    assert sim_pool.main()==0
    contract=json.loads((job/'pool_contract.json').read_text())
    registry=json.loads((job/'slots_registry.json').read_text())
    assert contract['parent_identity']['pid']==os.getpid()
    assert registry['0']['pid']==os.getpid()
    assert sum('pyrualean_forecast.pool_slot' in c for c in commands)==1
    assert sum('pyrualean_forecast.shared_model' in c for c in commands)==(role=='bmk_central' and condition=='C')
    if condition=='B':assert not (job/'shared_model_capabilities.json').exists()
