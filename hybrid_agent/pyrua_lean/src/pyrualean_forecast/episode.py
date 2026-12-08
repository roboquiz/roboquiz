"""Source-bound evaluation24 input staging + original online play_episode.

The input and A800 operational adapters are pinned historical infrastructure.
No candidate toolkit, ReviewBackend, motion wrapper or forced-scoring prompt is imported.
"""
from __future__ import annotations
import argparse
import difflib
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .accounting import RUN, check_budget, session
from .gateway import ENDPOINT, MODEL, ROUTES, GatewayTransport
from .tool import install, TOOL_DESCRIPTION_VERSION, PredictionLimits, tool_spec, EXECUTION_BINDING_SCHEMA
from .prompt_integration import VERSION as PROMPT_SCHEME_VERSION

from .accounting import infra_root
LEGACY=infra_root()
CURRENT_OUTPUT=None


def source_revision():
    # play_episode deliberately changes cwd to the policy's scratch workspace.
    return subprocess.check_output(['git','-C',str(Path(__file__).resolve().parents[2]),
                                    'rev-parse','HEAD'],text=True).strip()


def main():
    global CURRENT_OUTPUT
    p=argparse.ArgumentParser();p.add_argument('--case-spec',type=Path,required=True);p.add_argument('--name',required=True)
    p.add_argument('--condition',choices=['B','C'],required=True);p.add_argument('--client-config',type=Path)
    p.add_argument('--split',choices=['development','test'],required=True)
    p.add_argument('--prompt-variant',choices=['original','integrated'],default='original')
    p.add_argument('--plan-registry', action='store_true', help='Independent v8 interface; never enable in frozen v7 cohort')
    from .forecast_prompt import VARIANTS as FORECAST_VARIANTS
    p.add_argument('--forecast-variant',choices=list(FORECAST_VARIANTS),default='v0',help='native_forecast_v14 prompt variant (pre-registered, condition C only)')
    p.add_argument('--agent-route',choices=list(ROUTES),default=None,help='DeepSeek API route (gateway | ark); default PYRUALEAN_AGENT_ROUTE or gateway')
    p.add_argument('--interface-profile',choices=['strict_v7','adaptive_v9','selected_stage_v10','complete_fragment_v12','native_continuation_v13','native_forecast_v14'],default='strict_v7')
    a=p.parse_args()
    CURRENT_OUTPUT=RUN/'episodes'/a.name
    from .pool_contract import validate_slot
    validate_slot(int(os.environ['PYRUALEAN_POOL_SLOT']),os.environ['PYRUALEAN_POOL_PARENT'],episode=True)
    route=a.agent_route or os.environ.get('PYRUALEAN_AGENT_ROUTE','gateway')
    if route not in ROUTES:raise ValueError('Unknown API route')
    agent=os.environ.get('PYRUALEAN_AGENT',ROUTES[route]['model'])
    if agent not in (ROUTES[route]['model'],'gpt-6.1-sol'):raise ValueError('Unqualified agent model')
    check_budget(a.split,reserve_s=7080)
    from pyrualean_full.dataset_inputs import assemble_source,stage_inputs,install_policy_gate
    from .inputs import validate_spec,stage_auxiliary_demonstration
    from pyrualean_full.a800_runtime import runtime_probe,stage_patches,install_render_gate
    from pyrualean_full.leased_entry import verify_torch_device
    from pyrualean.hosts import xpolicylab_robodojo as host
    from .offline_diagnostics import stage_native, summarize, note_exception, bind_metadata
    import pyrualean.play as play
    case=validate_spec(a.case_spec); out=RUN/'episodes'/a.name
    runtime_probe(out); identity=verify_torch_device()
    source=assemble_source(case,out); install_render_gate(); install_policy_gate(out,case)
    original_stage=host.lay_out; original_only=host.only_layout
    def save(path,value):path.write_text(json.dumps(value,indent=2,ensure_ascii=False,default=str)+'\n')
    def stage(bench,source,xpolicylab,**options):
        value=original_stage(bench,source,xpolicylab,**options);changes={}
        def change(path,text):
            before=path.read_text() if path.exists() else ''; path.write_text(text)
            changes[str(path.relative_to(bench))]=dict(before_sha256=hashlib.sha256(before.encode()).hexdigest(),
                after_sha256=hashlib.sha256(text.encode()).hexdigest(),diff=''.join(difflib.unified_diff(before.splitlines(True),text.splitlines(True))))
        stage_inputs(bench,out,case,change)
        stage_auxiliary_demonstration(bench,out,case,change)
        lab=Path(importlib.util.find_spec('isaaclab').origin).resolve().parents[3]
        exp_src=lab/'apps/isaaclab.python.kit';text=exp_src.read_text()
        needle='"isaacsim.asset.importer.urdf" = {version = "2.4.31", exact = true}'
        assert text.count(needle)==1
        exp=out/'isaaclab.clean.kit';exp.write_text(text.replace(needle,needle.replace('2.4.31','2.4.30')).replace('${app}',str(exp_src.parent)))
        cache=Path(os.environ['PYRUALEAN_SIMULATOR_CACHE']);cache.mkdir(parents=True,exist_ok=True)
        path=bench/'scripts/eval_policy.sh';text=path.read_text();assert text.count('KIT_ARGS=""')==1
        text=text.replace('KIT_ARGS=""',f'KIT_ARGS=" --/renderer/multiGpu/enabled=false --/renderer/activeGpu=0 --/physics/cudaDevice=0 --/crashreporter/enabled=false --portable-root {cache}/kit --/exts/omni.kit.registry.nucleus/cachePath={cache}/registry --/app/extensions/registryEnabled=false --/app/updateOrder/checkForHydraRenderComplete=1000 --/app/renderer/waitIdle=true --/app/hydraEngine/waitIdle=true --/log/file={out}/kit.log"')
        text=text.replace('python -u src/eval_client/main.py',f'python -u src/eval_client/main.py --experience {exp}')
        change(path,text)
        for path,text in stage_patches(bench,out).items():change(path,text)
        stage_native(bench,change)
        save(out/'operational_staging.json',dict(changes=changes,case_spec=case,
            native_execution_unchanged=True,native_task_predicates_unchanged=True,shared_B_C_staging=True))
        return value
    host.lay_out=stage;host.only_layout=lambda *args,**kwargs:None
    originals=install(play,condition=a.condition,acwm_config=a.client_config,out=out,
                      prompt_variant=a.prompt_variant,plan_registry=a.plan_registry,interface_profile=a.interface_profile,forecast_variant=a.forecast_variant)
    os.environ.update(PATH='python3'+os.environ['PATH'],
        CUDA_VISIBLE_DEVICES=os.environ['PYRUALEAN_CUDA_VISIBLE_DEVICES'],ROBODOJO_MAX_BASH_RETRIES='1',
        OMNI_KIT_ACCEPT_EULA='YES',SAM3_CHECKPOINT_PATH='./runs/caches')
    os.environ['PYRUALEAN_DIAGNOSTIC_DIR']=str(out/'offline_diagnostics')
    sim=simulator_identity()
    if sim['contact_metrics']:
        # 2026-11-09 (user decision, option B): contact forces + native action logs, installed by the infra harness layer.
        os.environ.update(PYRUALEAN_CONTACT_METRICS='1',ROBODOJO_ACTION_LOGGING='1')
    endpoint=ROUTES[route]['endpoint']
    if agent==ROUTES[route]['model']:
        transport=GatewayTransport(out/'requests',split=a.split,route=route)
    else:
        from pyrualean_full.openai_transport import OpenAITransport,OPENAI_ROOT
        endpoint=OPENAI_ROOT
        transport=OpenAITransport(out/'requests',model=agent,split=a.split,
            purpose='openai_full_episode_evaluation_dataset_id' if a.split=='test' else 'openai_development_episode_native_optional',
            https_proxy=os.environ.get('PYRUALEAN_OPENAI_PROXY'),reasoning_effort='high',
            episode_request_limit=None,history_policy='full',http_timeout_cap_s=None,
            transport_envelope='full',parallel_tool_calls=None,cache_policy='provider_default')
    started=time.time();revision=source_revision()
    effective_scheme={'strict_v7':PROMPT_SCHEME_VERSION,'adaptive_v9':'adaptive_optional_prompt_v9','selected_stage_v10':'shared_self_marked_stage_prompt_v10','complete_fragment_v12':'complete_fragment_stage_prompt_v12','native_continuation_v13':'native_fragment_continuation_prompt_v13','native_forecast_v14':'native_forecast_prompt_v14'}[a.interface_profile]
    effective_tool_version={'strict_v7':TOOL_DESCRIPTION_VERSION if a.condition=='C' else None,
        'adaptive_v9':'full_declared_adaptive_duration_v9','selected_stage_v10':'self_marked_registered_review_gate_v10','complete_fragment_v12':'complete_native_reference_fragment_v12','native_continuation_v13':'native_fragment_continuation_v13','native_forecast_v14':'native_forecast_v14_in_python'}[a.interface_profile]
    expected_prediction_description_sha=(hashlib.sha256(tool_spec(PredictionLimits())['description'].encode()).hexdigest()
                                        if a.condition=='C' and a.interface_profile=='strict_v7' else None)
    bind_metadata(out,dict(case_identity=a.name,condition=a.condition,model=agent,source_commit=revision,
        interface_profile=a.interface_profile,forecast_variant=a.forecast_variant,agent_route=route,agent_model=agent,
        duration_policy='native_forecast_v14_fragment_plus_hold' if a.interface_profile=='native_forecast_v14' else 'complete_native_reference_fragment_v12' if a.interface_profile in ('complete_fragment_v12','native_continuation_v13') else 'full_declared_adaptive_duration_v9' if a.interface_profile!='strict_v7' else 'strict_declared_coverage_v7',
        selected_node_gate=a.interface_profile in ('selected_stage_v10','complete_fragment_v12','native_continuation_v13'),
        shared_plan_registry=a.plan_registry or a.interface_profile in ('selected_stage_v10','complete_fragment_v12','native_continuation_v13'),
        plan_registry_version='native_fragment_continuation_v13' if a.interface_profile=='native_continuation_v13' else 'complete_native_reference_fragment_v12' if a.interface_profile=='complete_fragment_v12' else 'registered_native_plan_v8' if a.plan_registry or a.interface_profile in ('selected_stage_v10','complete_fragment_v12','native_continuation_v13') else None,
        prompt_variant=a.prompt_variant,prompt_scheme=effective_scheme,
        execution_binding_schema=EXECUTION_BINDING_SCHEMA,
        tool_description_version=effective_tool_version,
        tool_description_sha256=expected_prediction_description_sha,
        case_spec_sha256=hashlib.sha256(a.case_spec.read_bytes()).hexdigest(),
        pool_parent=os.environ.get('PYRUALEAN_POOL_PARENT'),pool_slot=os.environ.get('PYRUALEAN_POOL_SLOT'),
        core_native_source=str(source),GT_diagnostics_agent_input=False))
    try:
        with session(a.name,a.split,'native_online_episode'):
            result=play.play_episode(host.Cell('arx_x5',case['task'],case['seed'],cuda_device=0),out,
                arm='cells',model=agent,reasoning_effort='high',budget_s=5400,max_turns=100,
                images='on-demand',feedback='pure',guides=False,runtime='openai',
                robot='robodojo_xpl_rgb',primitives='no-vla',base_url=endpoint,
                boot_options=dict(source_root=str(source),xpolicylab_root=str(LEGACY/'XPolicyLab'),eval_seed=0,boot_timeout_s=900),
                openai_options=dict(transport=transport,max_tokens=8192,nudges=20,retries=10,
                    request_timeout_s=900,tool_choice='auto',image_max_side=0,temperature=None,
                    extra_body=dict(reasoning_effort='high')))
        save(out/'native_optional_entry.json',dict(condition=a.condition,model=agent,
             interface_profile=a.interface_profile,forecast_variant=a.forecast_variant,agent_route=route,agent_model=agent,
             duration_policy='native_forecast_v14_fragment_plus_hold' if a.interface_profile=='native_forecast_v14' else 'complete_native_reference_fragment_v12' if a.interface_profile in ('complete_fragment_v12','native_continuation_v13') else 'full_declared_adaptive_duration_v9' if a.interface_profile!='strict_v7' else 'strict_declared_coverage_v7',
             selected_node_gate=a.interface_profile in ('selected_stage_v10','complete_fragment_v12','native_continuation_v13'),
             shared_plan_registry=a.plan_registry or a.interface_profile in ('selected_stage_v10','complete_fragment_v12','native_continuation_v13'),
             plan_registry_version='native_fragment_continuation_v13' if a.interface_profile=='native_continuation_v13' else 'complete_native_reference_fragment_v12' if a.interface_profile=='complete_fragment_v12' else 'registered_native_plan_v8' if a.plan_registry or a.interface_profile in ('selected_stage_v10','complete_fragment_v12','native_continuation_v13') else None,
             primary_source='pyrualean.play.play_episode',source_commit=revision,
             native_execution=True,forced_candidates=False,forced_scores=False,tool_availability=a.condition=='C',
             runtime_identity=identity,api_attempts=transport.requests,end_to_end_s=time.time()-started,
             batch='integrated_prompt_v7' if a.interface_profile=='strict_v7' else a.interface_profile,
             interface_version={'strict_v7':'optional_prediction_v5','adaptive_v9':'adaptive_optional_v9','selected_stage_v10':'self_marked_registered_review_gate_v10','complete_fragment_v12':'complete_native_reference_fragment_v12','native_continuation_v13':'native_fragment_continuation_v13','native_forecast_v14':'native_forecast_v14_in_python'}[a.interface_profile],
             acwm_config=str(a.client_config) if a.condition=='C' else None,
             prompt_variant=a.prompt_variant,prompt_scheme=effective_scheme,
             execution_binding_schema=EXECUTION_BINDING_SCHEMA,
             tool_description_version=effective_tool_version,
             tool_description_sha256=expected_prediction_description_sha,
             pool_parent=os.environ.get('PYRUALEAN_POOL_PARENT'),pool_slot=os.environ.get('PYRUALEAN_POOL_SLOT')))
        finish_contact_metrics(out,dict(sim,**v15_versions(revision)))
        summarize(out,result,dict(case=case,name=a.name,source_commit=revision,model=agent,
                                  diagnostic_version='native_offline_cause_v1',batch='integrated_prompt_v7' if a.interface_profile=='strict_v7' else a.interface_profile))
        print(json.dumps({k:result.get(k) for k in ['status','environment_success','finish','reason','env_steps','policy_wall_s']},default=str),flush=True)
        # Normal strategy failure is still a completed observation; engineering acceptance differs from success.
        from .pool_slot import normal_result
        return 0 if normal_result(result) else 1
    except BaseException as error:
        note_exception(out,'episode_wrapper_exception',error)
        raise
    finally:
        host.lay_out=original_stage;host.only_layout=original_only
        play.ArmToolkit,play.build_prompt=originals[:2]
        from pyrualean import openai_runtime
        openai_runtime.NUDGE_TEXT=originals[2]


def simulator_identity():
    """The simulator harness this episode runs on (infra root and its recorded version); stamped into result.json and the receipt."""
    from .accounting import infra_root
    root=infra_root();prov=root/'PYRUALEAN_INFRA_PROVENANCE.json'
    info=json.loads(prov.read_text()) if prov.exists() else {}
    commit=info.get('sim_commit') or info.get('base_commit')
    if commit is None:
        try:commit=subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip()
        except Exception:commit=None
    return dict(sim_root=str(root),sim_commit=commit,sim_version=info.get('sim_version'),
                contact_metrics=(root/'pyrualean_full'/'contact_metrics.py').is_file())


def v15_versions(revision):
    """v15: which log / snapshot versions this episode wrote (switches off = the v14.5 outputs)."""
    from . import scene_v2, stage_log, snapshot
    return dict(harness_commit=revision,
                scene_states_version=scene_v2.VERSION if scene_v2.enabled() else 'scene_states_v1',
                stage_log_version=stage_log.VERSION if stage_log.enabled() else None,
                snapshot_version=snapshot.VERSION if (snapshot.enabled() or os.environ.get(snapshot.RESTORE)) else None,
                branch=dict(mode=os.environ.get(snapshot.MODE), snapshot=os.environ.get(snapshot.RESTORE)) if os.environ.get(snapshot.RESTORE) else None)


def finish_contact_metrics(out,sim):
    """Stamp the simulator identity into result.json; run the vendored compute_metrics on the episode's Metrics logs (never fatal)."""
    path=out/'result.json'
    if path.exists():
        value=json.loads(path.read_text());value.update(sim_root=sim['sim_root'],sim_commit=sim['sim_commit'],sim_version=sim['sim_version'])
        value.update({k:sim[k] for k in ('harness_commit','scene_states_version','stage_log_version','snapshot_version','branch') if k in sim})
        path.write_text(json.dumps(value,indent=2,ensure_ascii=False,default=str)+'\n')
    if not sim['contact_metrics']:return
    metrics=out/'Metrics';summary=dict(schema='pyrualean.contact_metrics_episode.v1',**sim)
    states=sorted(metrics.glob('*.states.jsonl')) if metrics.is_dir() else []
    rows=available=0;peak=0.0
    for f in states:
        for line in f.read_text(errors='replace').splitlines():
            try:row=json.loads(line)
            except Exception:continue
            if row.get('kind')=='metadata' or 'contacts' not in row:continue
            rows+=1;seen=False
            for pairs in row['contacts'].values():
                for pair in pairs.values():
                    norms=pair.get('finger_force_norms_n') if pair.get('status')=='available' else None
                    if norms:seen=True;peak=max(peak,max(norms))
            available+=seen
    summary.update(states_files=[str(x) for x in states],actions_files=[str(x) for x in sorted(metrics.glob('*.actions.jsonl'))] if metrics.is_dir() else [],
                   state_rows=rows,rows_with_available_finger_force=available,peak_finger_force_n=peak)
    events=out/'contact_metrics_events.jsonl'
    summary['harness_events']=[json.loads(l) for l in events.read_text().splitlines() if l.strip()][-20:] if events.exists() else []
    summary['harness_disabled']=next((e for e in summary['harness_events'] if e.get('kind')=='disabled'),None)
    if states:
        with (metrics/'compute_metrics.log').open('w') as log:
            code=subprocess.run([sys.executable,'-m','pyrualean_full.roboexam_metrics.compute_metrics',str(metrics),
                                 '--output',str(metrics/'metrics_summary.json')],stdout=log,stderr=subprocess.STDOUT,timeout=600).returncode
        summary.update(compute_metrics_returncode=code,metrics_summary=str(metrics/'metrics_summary.json') if (metrics/'metrics_summary.json').exists() else None)
    (out/'contact_metrics_summary.json').write_text(json.dumps(summary,indent=2,default=str)+'\n')


if __name__=='__main__':
    try:exit_code=main()
    except Exception as error:
        if CURRENT_OUTPUT is not None:
            from .offline_diagnostics import note_exception
            note_exception(CURRENT_OUTPUT,'bootstrap_or_episode_exception',error)
        raise
    else:raise SystemExit(exit_code)
