"""Explicit evaluation24 inputs; never reads recorded future actions or expert code.

Simulator hooks are installed in private source copies after AppLauncher starts.
Published task classes, layout checks and success predicates remain authoritative.
"""
from pathlib import Path
import hashlib,json,math,sys,time

def read(p): return json.loads(Path(p).read_text())
def save(p,value): Path(p).write_text(json.dumps(value,indent=2,ensure_ascii=False,default=str)+'\n')
def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def require_adapter_namespace(root):
    """Different frozen pipelines must never share Python's import cache."""
    package=sys.modules.get('robodojo_data_generation')
    if package is not None:
        paths=[Path(p).resolve() for p in getattr(package,'__path__',[])]
        if not paths or not all(p.is_relative_to(Path(root).resolve()) for p in paths):
            raise RuntimeError('Frozen pipeline namespace differs; validate/run each source in a fresh process')

def assemble_source(case,out):
    """Expose an immutable source snapshot to the native host's checkout interface.

    Published Classify snapshots omit shell launchers because their evaluator
    launches main.py directly. Supply the existing tested launcher only; all
    simulation/task/config code still comes from the qualified source snapshot.
    """
    from .config import ROOT
    native=Path(case['source_root']);root=Path(out)/'input_source_root';root.mkdir(exist_ok=False)
    for p in native.iterdir():
        if p.name.startswith('.') or p.name=='__pycache__':continue
        (root/p.name).symlink_to(p,target_is_directory=p.is_dir())
    if not (root/'scripts').exists():(root/'scripts').symlink_to(ROOT/'scripts',target_is_directory=True)
    if not (root/'Assets').exists() and case.get('asset_root'):
        assets=Path(case['asset_root'])
        if not assets.is_dir():raise ValueError('Source-locked native assets are unavailable')
        (root/'Assets').symlink_to(assets,target_is_directory=True)
    save(Path(out)/'source_assembly.json',dict(native_source=str(native),host_source=str(root),
        shell_launcher_fallback=not (native/'scripts').is_dir(),simulation_and_task_code_replaced=False))
    return root
def validate_spec(path):
    case=read(path)
    if case['schema']!='pyrualean.evaluation24_id_input.v1' or case['family']!='ID':
        raise ValueError('Explicit frozen dataset ID input required')
    for ref in case['refs']:
        if digest(ref['path'])!=ref['sha256']:raise ValueError('Changed frozen input: '+ref['path'])
    if case['route']=='classify_v4':
        require_adapter_namespace(case['adapter_source_root'])
        sys.path.insert(0,case['adapter_source_root'])
        from robodojo_data_generation.classify_source_runtime import validate_source_runtime
        runtime=validate_source_runtime(read(case['profile_path']))
        if case['qualified_case']['source_episode_id']!=case['source_episode_id']:raise ValueError('Wrong source episode')
        case['source_runtime']=runtime
    elif case['route']=='new7_native':
        require_adapter_namespace(Path(case['pipeline_root'])/'src')
        sys.path.insert(0,str(Path(case['pipeline_root'])/'src'))
        from robodojo_data_generation.new_scenes.runtime import verify_runtime
        from robodojo_data_generation.new_scenes.scene import read_scene
        from robodojo_data_generation.new_scenes.validation import validate_packet
        lock=verify_runtime(case['runtime_lock_path'])
        if lock['repo_root']!=case['source_root']:raise ValueError('Wrong native new7 source')
        if case.get('asset_root')!=lock['asset_root']:raise ValueError('Wrong source-locked new7 assets')
        packet=read_scene(case['scene_directory']);validate_packet(packet)
        if packet['manifest']['scene_seed']!=case['seed'] or packet['manifest']['task_name']!=case['task']:raise ValueError('Wrong new7 input identity')
    elif case['route']=='pack_small_native':
        require_adapter_namespace(Path(case['pipeline_root'])/'src')
        sys.path.insert(0,str(Path(case['pipeline_root'])/'src'))
        layout=read(case['layout_path']);runtime=read(case['runtime_resolved_path'])
        if runtime['task_env']['program']!='ABCD' or case['task']!='pack_mixed_objects_into_box_v1':
            raise ValueError('Unqualified Pack program or task')
        manifest=read(Path(case['scene_directory'])/'episode_manifest.json')
        validation=manifest['validation']
        if not (validation['task_semantics_passed'] and validation['action_qualified']):
            raise ValueError('Pack dataset semantic/action input is not qualified')
        if case.get('evidence_scope')!='diagnostic_functional_variant_official_time_unqualified':
            raise ValueError('Pack SMALL requires its explicit official-time limitation')
    elif case['route']=='pour_native':
        require_adapter_namespace(Path(case['pipeline_root'])/'src')
        seed=read(Path(case['scene_directory'])/'canonical_fluid_start.json')['seed']
        if case['task']!='pour_liquid_into_cup' or seed['version']!='pour_liquid_into_cup.canonical_fluid.v1':
            raise ValueError('Wrong canonical single-bottle fluid input')
        if not read(Path(case['scene_directory'])/'canonical_start.json')['passed']:
            raise ValueError('Source fluid input has no accepted canonical start')
    elif case['route']=='match_native':
        require_adapter_namespace(Path(case['pipeline_root'])/'src')
        if case['task']!='match_and_pick_from_conveyor' or case['physics_device']!='cuda:0':
            raise ValueError('Wrong native conveyor source route')
        if case['evidence_scope']!='native_functional_development_source_no_independent_holdout_or_strict_clean_admission_claim':
            raise ValueError('Conveyor development/holdout limitations must be retained')
        meta=read(Path(case['scene_directory'])/'episode_manifest.json')
        initial=read(Path(case['scene_directory'])/'native_initialization_contract_result.json')
        if not meta['validation']['success'] or meta['independent_holdout'] is not False:
            raise ValueError('Wrong original native functional qualification or source holdout flag')
        labels={'target0','target1','other0','other1','other2'}
        if (initial['native_reset_ticks']!=300 or initial['native_dt']!=.004 or initial['recorded_Task_steps']!=0
            or initial['no_post_frame_zero_pose_writes'] is not True
            or set(initial['positive_belt_contact_after_settling'])!=labels
            or not all(initial['positive_belt_contact_after_settling'].values())):
            raise ValueError('Source dynamic input has no matching native canonical contract')
        manifest=read(case['conveyor_scene_manifest'])
        task_path=Path(case['source_root'])/'task/RoboDojo/tasks/match_and_pick_from_conveyor.py'
        if digest(task_path)!=case['native_task_sha256'] or digest(task_path)!=manifest['task_source']['sha256']:
            raise ValueError('Wrong source native lift predicate')
        helper=read(case['conveyor_helper_manifest'])
        if helper['output']['path']!=case['conveyor_helper_module'] or helper['output']['sha256']!=digest(case['conveyor_helper_module']):
            raise ValueError('Frozen source input helper changed')
    elif case['route']!='native_layout':
        raise ValueError('Dataset runtime route not yet qualified: '+case['route'])
    return case

def stage_inputs(bench,out,case,change):
    import yaml,shutil
    # SOURCE_PARTS predates the published prompt-task adapters. Copy this small
    # native package too, so the child never falls through to another checkout.
    metrics=Path(case['source_root'])/'Metrics'
    if metrics.is_dir():shutil.copytree(metrics,bench/'Metrics',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    sync=bench/'env/camera_manager/capture/render_sync.py'
    if not sync.exists():
        from .config import ROOT
        change(sync,(ROOT/'env/camera_manager/capture/render_sync.py').read_text())
    if case['route']=='classify_v4':
        # This qualified snapshot adds an optional timing recorder. Its server
        # is byte-identical to the tested bridge server; preserve its client
        # instrumentation rather than discarding a native constructor argument.
        native=Path(case['source_root'])/'XPolicyLab/client_server/ws'
        if (native/'model_server.py').read_bytes()!=(bench/'XPolicyLab/client_server/ws/model_server.py').read_bytes():
            raise ValueError('Unqualified native websocket server protocol difference')
        change(bench/'XPolicyLab/client_server/ws/model_client.py',(native/'model_client.py').read_text())
    runtime=read(case['runtime_resolved_path'])
    top=yaml.safe_load((bench/'env_cfg/arx_x5.yml').read_text())
    for name in ('sim','scene','camera','robot'):
        cfg=runtime[name]
        if name=='sim':
            cfg['scene']['num_envs']=1;cfg['seed']=[case['seed']]
        change(bench/'env_cfg'/name/(top['config'][name]+'.yml'),yaml.safe_dump(cfg,sort_keys=False))
    change(bench/'task/RoboDojo/config'/(case['task']+'.yml'),yaml.safe_dump(runtime['task_env'],sort_keys=False))
    spec=out/'effective_case_spec.json';save(spec,case)
    # Imported after SimulationApp. No AppLauncher or task internals imported in parent.
    p=bench/'src/eval_client/eval_env.py'
    change(p,p.read_text()+f'\nfrom pyrualean_full.dataset_inputs import install_simulator_inputs as _dataset_install\n_dataset_install(globals(), {str(spec)!r}, {str(out)!r})\n')
    p=bench/'XPolicyLab/policy/PyRUA_Lean/deploy.py';text=p.read_text()
    needle='            obs = TASK_ENV.get_obs()\n'
    if text.count(needle)!=1:raise ValueError('Unknown native observation entry')
    text=text.replace(needle,needle+f'            obs["instruction"] = {case["instruction"]!r}\n')
    if case['route']=='new7_native':
        needle='    if task_env.is_episode_end() or not hasattr(task_env, "success"):\n'
        if text.count(needle)!=1:raise ValueError('Unknown native finish entry')
        text=text.replace(needle,'    if hasattr(task_env,"finalize_dataset_trial"):\n        task_env.finalize_dataset_trial()\n        return\n'+needle)
    change(p,text)

def install_simulator_inputs(namespace,spec_path,out):
    """Route before first reset; record real postconditions before paid policy work."""
    import os
    case=read(spec_path);out=Path(out)
    # 2026-11-09 (user decision, option B): contact forces and native action logs for every bench, installed here so no source
    # tree or success predicate changes (pyrualean_full/contact_metrics.py; versioned in PyRUA-Lean integrations/robodojo_infra/metrics).
    contact=os.environ.get('PYRUALEAN_CONTACT_METRICS')=='1'
    source_layout=read(case['layout_path']);program=source_layout.get('task_program')
    native_layout_path=case['layout_path']
    if program is not None:
        if program['schema_version']!='benchmark2027.task_program.v1' or program['task_name']!=case['task']:
            raise ValueError('Wrong source task-program binding')
        from .dataset_program import native_physical_layout,bind_registry
        import importlib
        native_layout_path=str(out/'native_physical_layout.json')
        save(native_layout_path,native_physical_layout(source_layout))
        bind_registry(importlib.import_module('task.RoboDojo.task_registry'),case['task'],program,out)
    for p in reversed(case.get('adapter_source_roots',[case.get('adapter_source_root','')])):
        if p:sys.path.insert(0,p)
    from env.seed_manager.seed_manager import SeedManager
    if contact:
        from .contact_metrics import install_classes
        install_classes(out)
    if case['route']=='classify_v4':
        from robodojo_data_generation.classify_repaired_evaluation import install_input_route
        module=sys.modules[namespace['__name__']]
        install_input_route(SeedManager,module,case['qualified_case'],case['source_runtime'],str(out))
    else:
        def seed_init(self,completed_layout_ids=None,abandoned_layout_ids=None):
            if self.task_name!=case['task']:raise ValueError('Dataset task routing mismatch')
            seed=case['seed'];self.eval_seed=0
            self.seed_info={seed:{'scene_layout':native_layout_path}}
            self.seed_list=[seed];self.st_idx,self.ed_idx,self.idx=0,1,0
            self.type,self._current_batch_seeds='eval',None
        SeedManager.init_eval=seed_init
    original=namespace['create_eval_env']
    def create(config,app,*args,**kwargs):
        if case['route']=='new7_native':
            from .dataset_new7 import prepare_class
            prepare_class(case)
        if case['route']=='match_native':
            from .dataset_conveyor import prepare_class as prepare_conveyor
            prepare_conveyor(case,out,app)
        env=original(config,app,*args,**kwargs)
        if env.num_envs!=1:raise ValueError('Exactly one dataset environment required')
        env.evaluation_episode_dirs=[str(Path(case['layout_path']).parent)]
        if case['route']=='match_native':env.evaluation_episode_dirs=[case['scene_directory']]
        if case['route']=='new7_native':
            from .dataset_new7 import attach_sdk_reward_bridge
            attach_sdk_reward_bridge(env)
        from env.camera_manager.capture.render_sync import wait_for_latest_cameras,zero_delay_active,dispatcher_time
        needs_fence=not (Path(case['source_root'])/'env/camera_manager/capture/render_sync.py').is_file()
        original_obs=env.get_obs_batch
        def current_observation(*args,**kwargs):
            if not zero_delay_active():raise RuntimeError('Current-frame camera startup settings are not active')
            before=int(env.sim._sim_step_counter)
            publisher=getattr(env,'_button_visual_publication',None)
            if case['task']=='hold_button_until_cue' and publisher is not None:
                # The source B11 observer publishes actual cue transitions and
                # fences ordinary RGB without advancing its physical clock.
                native_render=env.render;receipts=[]
                def observe():
                    receipt=publisher.observe();receipts.append(receipt);return receipt
                env.render=observe
                try:result=original_obs(*args,**kwargs)
                finally:env.render=native_render
                if not receipts:raise RuntimeError('Native SDK observation did not invoke B11 render fence')
                passes=sum(r['fixed_render_updates'] for r in receipts)
            else:
                passes=wait_for_latest_cameras(env) if needs_fence else 0
                result=original_obs(*args,**kwargs)
            after=int(env.sim._sim_step_counter)
            if after!=before:raise RuntimeError('Rendering unexpectedly advanced task physics')
            with (out/'camera_current_frame_audit.jsonl').open('a') as f:
                f.write(json.dumps(dict(physics_step_before=before,physics_step_after=after,
                    operational_fence_added=needs_fence,render_passes=passes,dispatcher_stamp=dispatcher_time(),zero_delay_active=True))+'\n')
            return result
        env.get_obs_batch=current_observation
        native_reset=env.reset;lm=env.scene_manager.layout_manager;native_gate=lm.check_layout_stability
        gates=[]
        def stability(*args,**kwargs):
            if case['route']=='new7_native':
                # Generic layout checks use success as a pretrial sentinel;
                # new7 reset uses it as task progress. No trial is active here.
                if env._trial_active or env._machine is not None:raise RuntimeError('Layout gate cannot reset active task flags')
                save(out/'new7_layout_gate_status_adapter.json',dict(phase='before_native_layout_check',
                    original_success=list(env.success),native_layout_initial_sentinel=True,task_trial_active=False,
                    native_stability_predicate_unchanged=True))
                env.success=[True];env.end_flag=[False]
            if case['route']=='match_native':
                from .dataset_conveyor import qualify_dynamic_layout
                result=qualify_dynamic_layout(env,case,out)
            else:
                result=native_gate(*args,**kwargs)
            if result[0] and not result[1] and case['route'] in ('native_layout','pack_small_native','pour_native'):
                from .dataset_pose import install
                install(env,out)
            gates.append(result)
            save(out/'dataset_native_stability.json',gates)
            return result
        lm.check_layout_stability=stability
        def reset(*args,**kwargs):
            result=native_reset(*args,**kwargs)
            if case['task']=='press_by_number' and case.get('press_restore_source_canonical_before_first_policy'):
                from .dataset_press_admission import restore_source_start
                restore_source_start(env,case,out)
            if not gates or not gates[-1][0] or gates[-1][1]:raise RuntimeError('Native stability check failed')
            actual=[]
            extra={}
            def plain(x):
                if hasattr(x,'detach'):x=x.detach().cpu().numpy()
                if hasattr(x,'tolist'):return x.tolist()
                return x
            if case['route']=='classify_v4':
                receipts=list(out.glob('initialization_reset_*/CUDA_ACTOR_POOL_RESET.json'))
                if len(receipts)!=1:raise RuntimeError('Missing unique source CUDA actor reset receipt')
                receipt=read(receipts[0])
                for binding in receipt['active_bindings']:
                    pos,rot=lm.get_instance_pose(0,inst_name=binding['inst_name'])
                    values=plain(pos)+plain(rot)
                    if not all(math.isfinite(v) for v in values):raise ValueError('Nonfinite actual input pose')
                    actual.append(dict(label=binding['label'],instance=binding['inst_name'],pose=values))
            elif case['route']=='new7_native':
                from .dataset_new7 import initialize,install_verdict_bridge
                extra=initialize(env,case,out);actual=extra['actual_initial_poses']
                install_verdict_bridge(env,out)
            elif case['route']=='match_native':
                from .dataset_conveyor import finalize_initial_input
                extra=finalize_initial_input(env,case,out);actual=extra['actual_initial_poses']
            elif case['route']=='pack_small_native':
                from .dataset_pack import initialize
                extra=initialize(env,case,out);actual=extra['actual_initial_poses']
            else:
                if case['route']=='pour_native':
                    from .dataset_pour import initialize
                    extra=initialize(env,case,out)
                for name,records in lm.object_records_by_type.items():
                    if name not in ('Rigid','Articulation','Garment'):continue
                    for record in records.layout_records_by_env[0]:
                        pos,rot=lm.get_instance_pose(0,inst_name=record['inst_name'])
                        values=plain(pos)+plain(rot)
                        if not all(math.isfinite(v) for v in values):raise ValueError('Nonfinite actual dataset pose')
                        actual.append(dict(label=record.get('label'),instance=record['inst_name'],pose=values))
            control_dt=float(env.obs_manager.collect_interval)*float(env.sim.physics_dt)
            device=str(env.sim_cfg.sim.device)
            if abs(control_dt-.04)>1e-8 or device!=case['physics_device']:raise ValueError('Source physics or SDK25Hz mismatch')
            if env.task_name!=case['task'] or env.env_seeds!=[case['seed']]:raise ValueError('Wrong active task/seed')
            if not zero_delay_active():raise ValueError('Native current-frame camera settings unavailable')
            if program is not None and getattr(env,'task_program',None)!=program:
                raise ValueError('Actual native task-program class was not installed')
            imports={}
            for name in ['env.environment.base_env','src.eval_client.eval_env','task.RoboDojo.tasks.'+case['task'],'Metrics.prompt_adapter','client_server.ws.model_client']:
                module=sys.modules.get(name);file=getattr(module,'__file__',None)
                if file:
                    file=str(Path(file).resolve());imports[name]=file
                    if not Path(file).is_relative_to((out/'bench').resolve()):raise ValueError('Native task import escaped private source copy: '+name)
            save(out/'dataset_input_verified.json',dict(passed=True,case_key=case['case_key'],source_episode_id=case['source_episode_id'],
                layout_path=case['layout_path'],layout_sha256=digest(case['layout_path']),instruction=case['instruction'],
                physical_layout_path=native_layout_path,physical_layout_sha256=digest(native_layout_path),
                native_task_program=getattr(env,'task_program',None),
                physics_device=device,control_dt_s=control_dt,step_limit=int(env.step_lim),active_seed=env.env_seeds,
                native_stability=gates,actual_initial_poses=actual,native_imports=imports,camera_zero_delay_active=True,
                camera_fence_added_for_legacy_source=needs_fence,task_criteria_unchanged=True,new7=extra,pid=os.getpid(),time_unix=time.time()))
            if case['task']=='press_by_number' and case.get('press_readback_helper_module'):
                from .dataset_press_admission import inspect_start
                press=inspect_start(env,case,out)
                verified=read(out/'dataset_input_verified.json')
                verified['press_initial_joint_admission']=dict(
                    receipt=str(out/'press_initial_joint_admission.json'),
                    receipt_sha256=digest(out/'press_initial_joint_admission.json'),
                    measured_source_release_and_settle=press['measured_source_release_and_settle_criterion_passed'],
                    all_actual_drive_targets_available=press['all_actual_drive_targets_available'],
                    all_actual_targets_match_authored=press['all_actual_targets_match_authored'])
                verified['passed']=bool(verified['passed'] and press['source_input_matches'])
                save(out/'dataset_input_verified.json',verified)
                if os.environ.get('PYRUALEAN_PRESS_INPUT_PROBE_ONLY')=='1':
                    raise RuntimeError('EXPECTED_PRESS_INPUT_PROBE_COMPLETE_BEFORE_FIRST_POLICY_OBSERVATION')
                if not verified['passed']:
                    raise RuntimeError('Source Press articulation initialization not measured qualified')
            return result
        env.reset=reset
        if contact:
            from .contact_metrics import attach
            attach(env,out)
        return env
    namespace['create_eval_env']=create

def install_policy_gate(out,case):
    from pyrualean.hosts import xpolicylab_robodojo_rgb as rgb
    original=rgb.dump_card
    def gated(toolkit,cell,folder):
        report=read(Path(out)/'dataset_input_verified.json')
        if not(report['passed'] and report['case_key']==case['case_key'] and report['layout_sha256']==digest(case['layout_path'])):
            raise RuntimeError('Actual dataset initialization not qualified; no paid model request')
        return original(toolkit,cell,folder)
    rgb.dump_card=gated
