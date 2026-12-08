"""Scoped simulator-side pilot: source snapshots read only, outputs isolated."""
import copy, gzip, hashlib, importlib.util, json, os, time, traceback
from pathlib import Path
import numpy as np

RESTORE_BASE='./hybrid_agent/pyrua_lean'

def plain(v):
    if isinstance(v,dict):return {str(k):plain(x) for k,x in v.items()}
    if isinstance(v,(tuple,list)):return [plain(x) for x in v]
    if hasattr(v,'detach'):return v.detach().cpu().tolist()
    if hasattr(v,'tolist'):return v.tolist()
    if v is None or isinstance(v,(str,int,float,bool)):return v
    return repr(v)

def save(p,d):p.write_text(json.dumps(plain(d),indent=2)+'\n')

def capture_oracle_requests(env):
    """Capture only while the policy is waiting and the live simulator is stationary."""
    from pyrualean_forecast import snapshot
    from pyrualean_forecast.offline_diagnostics import clock_state

    root=Path(os.environ['PYRUALEAN_DIAGNOSTIC_DIR']).parent
    directory=root/'oracle_snapshot_requests'
    for request in sorted(directory.glob('*.json')):
        data=json.loads(request.read_text())
        out=Path(data['destination']).resolve()
        out.relative_to(root.resolve())
        receipt=out/'capture.json'
        if receipt.exists():
            continue
        step=int(env.take_action_cnt[0])
        clock=clock_state(env)
        assert step==data['step']
        if data.get('geometry_only'):
            from replay_geometry_v1 import capture
            def cameras(current):
                vision=current.get_obs_batch()[0]['vision']
                return {camera:np.asarray(vision[camera]['color'],dtype=np.uint8)
                        for camera in ('cam_head','cam_left_wrist','cam_right_wrist')}

            geometry=capture(env,snapshot,out,clock_state,frames=cameras)
            assert clock==clock_state(env)
            save(out/'restore_full_readback.json',dict(capture_failures=[],all_fields={},
                 readback_is_live_capture=True,clock=clock))
            tmp=receipt.with_suffix('.writing')
            save(tmp,dict(passed=geometry['physics_before_after_exact'],step=step,clock=clock,
                 snapshot_fingerprint=data['snapshot_fingerprint']))
            tmp.replace(receipt)
            continue
        name='oracle_live'
        manifest=snapshot.capture(env,out,step,name)
        captured=out/'snapshots'/f'{step:06d}_{name}'
        raw=json.loads((captured/'manifest.json').read_text())
        assert clock==clock_state(env) and raw['step']==step
        tmp=receipt.with_suffix('.writing')
        save(tmp,dict(passed=True,step=step,snapshot_directory=str(captured),clock=clock,
             snapshot_fingerprint=data['snapshot_fingerprint'],manifest_failures=manifest['failures']))
        tmp.replace(receipt)


def local_outcome(env):
    m=getattr(env,'_machine',None)
    if m is None:
        protocol=getattr(env,'_decision_replay_legacy_protocol',None)
        if protocol is None:return None
        from replay_legacy_state_v1 import capture,local_success
        return local_success(capture(env,protocol),protocol)
    if env.task_id=='find_category_outlier':
        # Native B01 is already a single local manipulation goal: the selected
        # object is held 8 cm above its initial center for 0.5 s, unsupported,
        # while the other objects remain within the native 2 cm tolerance.
        return bool(env._report['success'] and m.failed is None)
    if env.task_id=='set_button_colors':
        protocol=json.loads(Path(os.environ['PYRUALEAN_REPLAY_OUTCOME_PROTOCOL']).read_text()) if os.environ.get('PYRUALEAN_REPLAY_OUTCOME_PROTOCOL') else {}
        index=protocol.get('button_target_index',0);color=protocol.get('button_target_color',1)
        local=m._stable(list(m.buttons),.5,lambda row:row['computed_colors'][index]==color
            and all(row['button_ratios'][k]>=.9 and row['released'][k] is True for k in m.buttons))
        # A final task success may advance past this intermediate color. This
        # rule is frozen before new VLM outputs for the ID2 extension point.
        return bool((local or env._report['success']) and m.failed is None)
    if env.task_id=='place_between_references':
        from robodojo_data_generation.new_scenes.scene import object_center
        z0=float(object_center(m.objects['figurine'],m.anchors['figurine'])[2])
        lifted=m._stable(['figurine'],.25,lambda row:row['held_by'].get('figurine') in ('left','right')
            and row['supported'].get('figurine') is None and m.center('figurine',row)[2]-z0>=.05-1e-9)
        return bool((lifted or env._report['success']) and m.failed is None)
    if env.task_id=='hold_water_mug':
        lifted=m._stable(['cup'],.5,lambda row:row['held_by'].get('cup') in ('left','right')
            and row['supported'].get('cup') is None and row['poses']['cup'][2]-m.anchors['cup'][2]>=.05-1e-9
            and row['cup_tilt_deg']<=8+1e-9 and row['liquid'].get('passed') is True)
        return bool((lifted or env._report['success']) and m.failed is None)
    return None

def install():
    import pyrualean_forecast.snapshot as live
    spec=importlib.util.spec_from_file_location('pilot_frozen_restore75',RESTORE_BASE)
    s=importlib.util.module_from_spec(spec);spec.loader.exec_module(s)
    s.SETTLE_TICKS=0
    original_physics=s.write_physics
    def physics(env,arrays,manifest):
        import torch
        value=dict(arrays);objects={name:obj for _,name,obj in s._records(env)}
        for key,array in arrays.items():
            if key.startswith('object/') and key.endswith(('/joint_positions','/joint_velocities')):
                obj=objects[key.split('/')[1]]
                sample=obj.get_joint_positions() if key.endswith('/joint_positions') else obj.get_joint_velocities()
                if isinstance(sample,torch.Tensor):value[key]=torch.as_tensor(array,dtype=sample.dtype,device=sample.device)
        return original_physics(env,value,manifest)
    s.write_physics=physics
    def frames(env):
        clock=lambda:(env.sim._sim_step_counter,env.sim.sim.current_time_step_index,getattr(env,'_new7_tick',None),tuple(env.take_action_cnt))
        before=clock()
        observation=env.get_obs_batch()[0]
        assert clock()==before,'camera capture advanced physics or native action clock'
        if os.environ.get('PYRUALEAN_REPLAY_CAPTURE_HISTORY')=='1':
            from pyrualean_forecast.contracts import measured_ee20
            env._decision_replay_last_ee20=measured_ee20(plain(observation['state']))
        vision=observation.get('vision') or observation.get('observation') or observation
        out={}
        for key in ('cam_head','cam_left_wrist','cam_right_wrist'):
            value=vision[key]
            image=(value['color'] if 'color' in value else value.get('rgb')) if isinstance(value,dict) else value
            if hasattr(image,'detach'):image=image.detach().cpu().numpy()
            image=np.asarray(image)
            assert image.ndim==3 and image.shape[-1]==3 and image.dtype==np.uint8,(key,image.shape,str(image.dtype))
            out[key]=image.copy()
        return out
    s._frames=frames
    original=s.write_logical
    def logical(env,value):
        value=copy.deepcopy(value)
        # These are runtime destinations / connections, not scientific state.
        kept={}
        for key in ['save_dir','_stream_dir','run_id','host','port','device']:
            if key in value.get('task',{}):
                kept[key]=dict(source=plain(value['task'].pop(key)),branch=plain(getattr(env,key,None)))
        save(Path(os.environ['PYRUALEAN_DIAGNOSTIC_DIR']).parent/'runtime_path_isolation.json',kept)
        return original(env,value)
    s.write_logical=logical
    old_rebuild=s.rebuild_check_list
    s.rebuild_check_list=lambda env,*args: None if getattr(env,'_machine',None) is not None else old_rebuild(env,*args)
    def progress_native(env,total):
        if getattr(env,'_machine',None) is not None:
            report=copy.deepcopy(env._report)
            target=env._machine.initial.get('target_colors')
            colors=report.get('colors')
            stages=sum(int(a==b) for a,b in zip(colors,target)) if colors is not None and target is not None else int(report['success'])
            return dict(completed_check_stages=stages,native_rule_report=report,score=env.get_score(),
                task_tick=env._new7_tick,button_ratios=env.button_ratios() if colors is not None else None)
        protocol=getattr(env,'_decision_replay_legacy_protocol',None)
        if protocol is not None:
            from replay_legacy_state_v1 import capture
            return capture(env,protocol)
        from pyrualean_forecast.stage_log import progress
        return progress(env,env.reward_manager,total)
    def branch(env,episode,warning):
        episode=Path(episode);folder=os.environ[s.RESTORE]
        manifest,arrays,logical_state=s.load(folder)
        profile=os.environ.get('PYRUALEAN_REPLAY_OUTCOME_PROTOCOL')
        if profile and os.environ.get(s.MODE)=='geometry':
            selected=json.loads(Path(profile).read_text())
            if selected.get('family')=='cloth_source_prefix_probe_v1':
                from replay_cloth_prefix_v1 import run
                return run(env,episode,s,selected)
        new7=getattr(env,'_machine',None) is not None
        total=0 if new7 else len(env.reward_manager.check_list[0])
        machine=None
        if new7:
            from new7_rebuild_v1 import rebuild
            machine,proof=rebuild(os.environ[s.SOURCE],logical_state)
            save(episode/'new7_private_state_reconstruction.json',proof)
        manifest,report=s.restore(env,folder,episode/'restore_report.json')
        legacy_proof=None
        legacy_publish={}
        if not new7 and os.environ.get('PYRUALEAN_REPLAY_OUTCOME_PROTOCOL'):
            protocol=json.loads(Path(os.environ['PYRUALEAN_REPLAY_OUTCOME_PROTOCOL']).read_text())
            if protocol.get('family')=='legacy_native_progress_v1':
                from replay_legacy_state_v1 import initialize,record
                legacy_proof=initialize(env,episode,manifest,protocol,
                    classification_prompt=os.environ.get('PYRUALEAN_REPLAY_CLASSIFICATION_PROMPT_RESTORE'))
                native_take,native_end=env.take_action_batch,env.is_episode_end
                def legacy_take(*args,**kwargs):
                    value=native_take(*args,**kwargs)
                    record(env,'after_native_control')
                    return value
                def legacy_end(*args,**kwargs):
                    value=native_end(*args,**kwargs)
                    record(env,'after_native_end_check')
                    if legacy_publish.get('callback'):legacy_publish['callback']()
                    return value
                env.take_action_batch,env.is_episode_end=legacy_take,legacy_end
        oracle_path=os.environ.get('PYRUALEAN_REPLAY_BRANCH_ORACLE_REQUEST')
        if oracle_path:
            oracle=json.loads(Path(oracle_path).read_text())
            receipt=json.loads(Path(oracle['capture']).read_text())
            assert report['usable'] and manifest['step']==oracle['native_step']
            from pyrualean_forecast.offline_diagnostics import clock_state

            clock=receipt['clock']
            counters=manifest['info']['counters']
            simulation=env.sim
            context=simulation.sim
            assert counters['current_time_step_index']==clock['raw_sim_tick']
            assert list(env.take_action_cnt)==clock['native_client_actions']
            simulation._sim_step_counter=counters['sim_step_counter']
            simulation.common_step_counter=clock['backend_control_tick']
            delta=clock['raw_sim_tick']-context.current_time_step_index
            if delta:
                assert context.current_time_step_index==context._number_of_steps
                context._number_of_steps=clock['raw_sim_tick']
                context._current_time+=delta*float(context.get_physics_dt())
            restored_clock=clock_state(env)
            keys=('native_client_actions','raw_sim_tick','backend_control_tick')
            assert all(restored_clock[key]==clock[key] for key in keys),'Isolated GT clock readback differs'
            save(episode/'oracle_clock_restore.json',dict(source=clock,readback=restored_clock,
                private_sim_step_counter=simulation._sim_step_counter,physics_steps_added=0))
        rec_clock=manifest.get('rec_control_clock')
        if rec_clock is not None:
            source=Path(os.environ[s.SOURCE]);spec=json.loads((source/'effective_case_spec.json').read_text())
            takeover=json.loads((source/'rec24_takeover.json').read_text())
            assert rec_clock['phase']=='policy' and takeover['passed'] is True
            assert takeover['control_prefix_sha256']==spec['rec24']['hdf5']['control_sha256']
            assert rec_clock['replayed_steps']==takeover['replayed_steps']
            assert rec_clock['replayed_ticks']==takeover['takeover_tick']
            assert int(env.take_action_cnt[0])==rec_clock['native_policy_action_step']==manifest['step']
            # Historical prefix counters are provenance, not newly executed steps.
            # Native physical/task state is restored independently above.
            env._pyrualean_rec_clock={k:v for k,v in rec_clock.items() if k not in ['physics_tick','native_policy_action_step']}
            save(episode/'REC_anchor_binding.json',dict(passed=True,restored_from='qualified source post-takeover snapshot',
                source_rec_clock=rec_clock,source_takeover_sha256=hashlib.sha256((source/'rec24_takeover.json').read_bytes()).hexdigest(),
                source_case_spec_sha256=hashlib.sha256((source/'effective_case_spec.json').read_bytes()).hexdigest(),
                newly_replayed_prefix_controls=0,qualification_scope='source takeover qualification retained; this branch requires its own readback and short-window checks'))
        if machine is not None:
            env._machine=machine
            colors=copy.deepcopy(logical_state['task'].get('_visual_colors'))
            if colors is not None:
                env._visual_colors=None
                env._set_colors(colors)
            # Separate native evidence files for repeated isolated branches.
            provider=env._evidence_provider
            provider.stream.close()
            provider.output=episode/'new7_branch_evidence';provider.output.mkdir()
            provider.stream=gzip.open(provider.output/'physics_evidence.jsonl.gz','xt')
            if env.task_id=='hold_water_mug':
                from replay_particles_v1 import BranchParticles
                provider.particles.close()
                origin=float(env._new7_tick)*float(env.dt)
                provider.particles=BranchParticles(provider.output/'particle_evidence.hdf5',machine.initial['fluid']['expected_particle_count'],origin)
                provider.frame_time=origin
                raw=provider.read_raw()
                save(episode/'restored_particle_t0_readback.json',dict(task_time=origin,particle_row=raw['particle_row'],
                    particle_positions_sha256=raw['particle_positions_sha256'],native_fluid_binding=raw['native_fluid_binding'],
                    native_liquid_readback=provider.derive(raw)['liquid']))
            # Native bridge keeps terminal/final_requested in a closure, which
            # snapshot.logical never serialized. Recreate the unmodified bridge
            # after each restoration so a previous branch cannot end this one.
            from pyrualean_full.dataset_new7 import install_verdict_bridge
            install_verdict_bridge(env,episode)
            save(episode/'native_terminal_bridge_reconstruction.json',dict(reinitialized=True,
                native_predicate_unchanged=True,physics_steps_added=0,source='pyrualean_full.dataset_new7.install_verdict_bridge'))
        from pyrualean_forecast.offline_diagnostics import clock_state
        before=progress_native(env,total)
        actual=s.capture_physics(env)[0]
        all_fields={}
        for key,a in arrays.items():
            b=actual.get(key)
            all_fields[key]=dict(shape_match=b is not None and a.shape==b.shape,
                maximum_abs_error=float(np.abs(np.asarray(a,float)-np.asarray(b,float)).max()) if b is not None and a.shape==b.shape and a.size else None)
        save(episode/'restore_full_readback.json',dict(all_fields=all_fields,clock=clock_state(env),source_clock=manifest['info'].get('counters'),
                native_before=before,capture_failures=manifest.get('failures'),
                unresolved_capture_failures=legacy_proof['unresolved_capture_failures'] if legacy_proof else manifest.get('failures'),
                legacy_reference_reconstruction=legacy_proof,
                settle_ticks_added=0,restore_base=RESTORE_BASE))
        if not report['usable']:
            save(episode/'branch_result.json',dict(status='restore_unusable',restore=report));return True
        mode=os.environ.get(s.MODE,'plan')
        if mode=='geometry':
            from replay_geometry_v1 import capture
            geometry=capture(env,s,episode,clock_state)
            save(episode/'branch_result.json',geometry)
            if machine is not None:provider.stream.close()
            return True
        if mode=='agent':
            pre_render=s.capture_physics(env)[0];before_render_clock=clock_state(env)
            env.sim.sim.render()
            post_render=s.capture_physics(env)[0]
            images=s._frames(env)
            save(episode/'render_t0_invariance.json',dict(changed_keys=[k for k in pre_render if not np.array_equal(pre_render[k],post_render.get(k))],before_clock=before_render_clock,after_clock=clock_state(env)))
            np.savez_compressed(episode/'agent_t0_frames.npz',**images)
            source_start=int(env.take_action_cnt[0]);take=env.take_action_batch
            protocol_path=os.environ.get('PYRUALEAN_REPLAY_LOCAL_CLOSED_LOOP_PROTOCOL')
            protocol=json.loads(Path(protocol_path).read_text()) if protocol_path else {}
            action_ref=protocol.get('action_goal')
            action_goal=None
            action_observations=[]
            action_target_poses=[]
            action_success=None
            action_failed=False
            water_lift_started=False
            action_terminal=None
            interaction_progress={}
            legacy_lift=None
            pack_release=None
            numbered_button=None
            inside_native_control=False
            if action_ref:
                data=Path(action_ref['path']).read_bytes()
                assert hashlib.sha256(data).hexdigest()==action_ref['sha256']
                action_goal=json.loads(data)
                assert action_goal['kind'] in ('grasp_and_lift','button_press_release','close_laptop_lid',
                                              'release_into_native_box','numbered_button_press_release','release_into_classification_basket',
                                              'release_into_sorting_basket','release_into_toolbox','release_mug_on_peg','release_onto_tower_support','release_cover_cup','release_nested_bowl','slide_t_block','release_digit_onto_pad')
                if action_goal['kind']=='numbered_button_press_release':
                    assert machine is None and legacy_proof is not None
                    import replay_numbered_button_v1 as numbered
                    from pyrualean.robodojo import MOVE_TOL_M,TCP_OFFSET
                    assert MOVE_TOL_M==action_goal['tcp_reach_tolerance_m'] and TCP_OFFSET==action_goal['tcp_offset_m']
                    native=json.loads((episode/'press_initial_joint_admission.json').read_text())
                    for key,joint in action_goal['joints'].items():
                        observed=native['actual_joint_states'][key]
                        assert (observed['joint_name'],observed['lower'],observed['upper'])==(
                            joint['joint_name'],joint['lower'],joint['upper']),'Live spring limits differ'
                    values=numbered.ratios(action_goal,numbered.positions(action_goal,actual))
                    assert all(abs(v-action_goal['joints'][k]['anchor_ratio'])<=1e-4 for k,v in values.items())
                    manager=env.robot_manager
                    robots={robot.arm_name.split('_')[0]:robot for robot in manager.robot_list if robot.type=='target'}
                    assert set(robots)==set(numbered.ARMS)
                    for arm,robot in robots.items():
                        pose=plain(manager.get_real_endpose(robot,[0])[0])
                        assert np.allclose(pose,action_goal['anchor_eef'][arm],rtol=0,atol=1e-6),'Restored numbered button TCP differs'
                    interaction_progress=numbered.initial_progress(action_goal)
                    numbered_button=(manager,robots,int(env.sim._sim_step_counter),numbered)
                elif action_goal['kind'] in ('release_into_native_box','release_into_classification_basket',
                                             'release_into_sorting_basket','release_into_toolbox','release_mug_on_peg','release_onto_tower_support','release_cover_cup','release_nested_bowl','slide_t_block','release_digit_onto_pad'):
                    import replay_pack_release_v1 as release
                    native_table_release = (
                        machine is not None
                        and (env.task_id == 'mirror_pair_layout'
                             or (env.task_id == 'place_between_references'
                                 and action_goal['case_id'] == 'native_ds_v14_5oodC_195_place_between_references_S5_C_01_fbe8125_a2_nr3__f003'
                                 and action_goal['target'] == 'figurine'
                                 and action_goal.get('requires_upright') is True))
                        and action_goal.get('native_task') == env.task_id
                        and action_goal['kind'] == release.TOWER_KIND
                        and 'table_site' in action_goal and not action_goal['supports']
                        and action_goal['target'] in machine.objects
                        and abs(action_goal['table_site']['surface_m'] - machine.initial['table_z']) <= 1e-6
                    )
                    assert native_table_release or (machine is None and legacy_proof is not None)
                    from pyrualean_full.contact_metrics import STATE
                    observer=STATE['observer']
                    candidate=observer.candidates[0][action_goal['sim_name']]
                    assert candidate['layout_label']==action_goal['target'] and candidate['record_type']=='Rigid'
                    assert observer.config==action_goal['contact_config'] and observer.dt==action_goal['physics_dt_s']
                    assert action_goal['sim_name'] not in observer.sampler.errors.get(0,{})
                    anchor_capture=release.capture(action_goal,actual)
                    target_pose=anchor_capture['target']['pose']
                    source_pose=action_goal['source_anchor_pose']
                    if action_goal['kind'] in (release.SORTING_BASKET_KIND,release.TOOLBOX_KIND,release.MUG_KIND,release.TOWER_KIND,release.COVER_KIND,release.BOWL_KIND,release.PUSH_T_KIND,release.DIGIT_PAD_KIND):
                        same,sign=release.anchor_pose_equivalent(target_pose,source_pose)
                        assert same,'Restored release target position or rotation differs'
                        anchor_name={release.SORTING_BASKET_KIND:'sorting',release.TOOLBOX_KIND:'toolbox',release.MUG_KIND:'mug',release.TOWER_KIND:'tower',release.COVER_KIND:'cover',release.BOWL_KIND:'bowl',release.PUSH_T_KIND:'t_slide',release.DIGIT_PAD_KIND:'digit_pad'}[action_goal['kind']]
                        save(episode/f'{anchor_name}_anchor_pose_readback.json',dict(
                            captured=target_pose,source=source_pose,quaternion_sign=sign,
                            anchor_action_step=int(env.take_action_cnt[0])))
                    else:
                        assert np.allclose(target_pose,source_pose,rtol=0,atol=1e-6)
                    if action_goal['kind'] in release.BASKET_KINDS:
                        lm=env.scene_manager.layout_manager
                        basket=action_goal['basket_sim_name']
                        pos,rot=lm.get_instance_pose(0,relative=True,inst_name=basket)
                        assert np.allclose(plain(pos)+plain(rot),action_goal['source_basket_anchor_pose'],rtol=0,atol=1e-6)
                        assert np.allclose(lm.get_instance_bbox_vertices(basket,0),action_goal['basket_vertices'],rtol=0,atol=1e-6)
                    elif action_goal['kind'] in (release.TOWER_KIND,release.COVER_KIND,release.BOWL_KIND,release.PUSH_T_KIND):
                        lm=env.scene_manager.layout_manager
                        target=action_goal['sim_name']
                        layout_vertices=action_goal['source_layout_vertices'] if native_table_release else action_goal['bbox_vertices']
                        assert np.allclose(lm.get_instance_bbox_vertices(target,0),layout_vertices,rtol=0,atol=1e-6)
                        if native_table_release:
                            assert np.allclose(machine.objects[action_goal['target']]['bbox_vertices'],
                                               action_goal['bbox_vertices'],rtol=0,atol=1e-6)
                        if action_goal['kind']==release.PUSH_T_KIND:
                            pos,rot=lm.get_instance_pose(0,relative=True,inst_name=action_goal['pad_sim_name'])
                            same,_=release.anchor_pose_equivalent(plain(pos)+plain(rot),action_goal['pad_pose'])
                            assert same,'Restored T pad pose differs'
                            parser=env.reward_manager.func_parser
                            initial_z=float(parser.pre_state[0][target]['pose'][2])
                            assert abs(initial_z-action_goal['native_initial_z_m'])<=1e-6,'T block initial height differs'
                        for support in action_goal['supports']:
                            name=support['sim_name']
                            same,_=release.anchor_pose_equivalent(anchor_capture[support['label']]['pose'],support['anchor_pose'])
                            assert same,'Restored release support differs'
                            assert np.allclose(lm.get_instance_bbox_vertices(name,0),support['bbox_vertices'],rtol=0,atol=1e-6)
                    elif action_goal['kind']==release.DIGIT_PAD_KIND:
                        lm=env.scene_manager.layout_manager
                        pad=action_goal['box_sim_name']
                        pos,rot=lm.get_instance_pose(0,relative=True,inst_name=pad)
                        same,_=release.anchor_pose_equivalent(plain(pos)+plain(rot),action_goal['source_box_anchor_pose'])
                        assert same,'Restored digit pad pose differs'
                        assert np.allclose(lm.get_instance_bbox_vertices(pad,0),action_goal['pad_vertices'],rtol=0,atol=1e-6)
                        assert np.allclose(lm.get_instance_bbox_vertices(action_goal['sim_name'],0),action_goal['bbox_vertices'],rtol=0,atol=1e-6)
                    elif action_goal['kind']==release.MUG_KIND:
                        lm=env.scene_manager.layout_manager
                        rack=action_goal['box_sim_name']
                        pos,rot=lm.get_instance_pose(0,relative=True,inst_name=rack)
                        same,_=release.anchor_pose_equivalent(plain(pos)+plain(rot),action_goal['source_box_anchor_pose'])
                        assert same,'Restored mug rack pose differs'
                        for name,role,tag,expected in (
                            (action_goal['sim_name'],'active','handle',action_goal['handle_frames']),
                            (rack,'passive','handle_support_point',action_goal['all_peg_frames']),
                        ):
                            frames=lm.get_instance_metadata(env_idx=0,inst_name=name)[role]['functional'][tag]['frame']
                            assert np.allclose(frames,expected,rtol=0,atol=1e-6),'Live mug or rack frame differs'
                        parser=env.reward_manager.func_parser
                        native_z=float(parser.pre_state[0][action_goal['sim_name']]['pose'][2])
                        assert abs(native_z-action_goal['native_initial_mug_z'])<=1e-6,'Native initial mug height differs'
                    elif action_goal['kind']==release.TOOLBOX_KIND:
                        lm=env.scene_manager.layout_manager
                        box=action_goal['box_sim_name']
                        pos,rot=lm.get_instance_pose(0,relative=True,inst_name=box)
                        same,_=release.anchor_pose_equivalent(plain(pos)+plain(rot),action_goal['source_box_anchor_pose'])
                        assert same,'Restored toolbox pose differs'
                        for name,role,tag,geometry in (
                            (action_goal['sim_name'],'active','center',action_goal['tool_geometry']),
                            (box,'passive',action_goal['slot_tag'],action_goal['slot_geometry']),
                        ):
                            assert np.allclose(lm.get_instance_bbox_vertices(name,0),geometry['vertices'],rtol=0,atol=1e-6)
                            point,=lm.get_instance_metadata(env_idx=0,inst_name=name)[role]['functional'][tag]['frame']
                            assert np.allclose(point,geometry['point'],rtol=0,atol=1e-6),'Live toolbox functional frame differs'
                        assert env.reward_manager.func_parser is not None
                    else:
                        bound=json.loads((episode/'pack_initialization/bound_task_definition.SDK.json').read_text())
                        assert release.geometry_binding(bound,action_goal['target'])==release.geometry_binding(
                            release.definition(action_goal),action_goal['target']),'Live pack cavity or body hull differs'
                        native_policy=getattr(env.reward_manager,'stability_policy',None)
                        expected=action_goal['stability_policy']
                        assert (not native_policy and expected is None) or (
                            native_policy and expected and native_policy['sha256']==expected['sha256']
                        ),'Live Pack stability policy differs'
                        assert np.allclose(anchor_capture['box']['pose'],action_goal['source_box_anchor_pose'],rtol=0,atol=1e-6)
                    interaction_progress=release.initial_progress(action_goal)
                    pack_release=(observer,int(env.sim._sim_step_counter),release)
                elif action_goal.get('legacy_contact'):
                    assert machine is None and legacy_proof is not None and action_goal['kind']=='grasp_and_lift'
                    from pyrualean_full.contact_metrics import STATE
                    from replay_legacy_lift_v1 import readback as legacy_readback
                    observer=STATE['observer']
                    lm=env.scene_manager.layout_manager
                    target=action_goal['sim_name']
                    candidate=observer.candidates[0][target]
                    assert candidate['layout_label']==action_goal['target'] and candidate['record_type']=='Rigid'
                    assert observer.config==action_goal['contact_config']
                    assert target not in observer.sampler.errors.get(0,{})
                    bounds=lm.get_instance_bbox_vertices(target,0)
                    assert np.allclose(bounds,action_goal['bbox_vertices'],rtol=0,atol=1e-6),'Native asset bounds changed'
                    anchor_tick=int(env.sim._sim_step_counter)
                    legacy_lift=(observer,lm,target,anchor_tick,legacy_readback)
                else:
                    assert machine is not None and action_goal['target'] in machine.objects
                from replay_action_step_v1 import FRAMES_PER_CONTROL,advance_button_cycle,advance_lid_close,lift_readback
                if action_goal['kind']=='button_press_release':
                    assert set(machine.buttons)==set(action_goal['anchor_poses'])
                    assert all(button.phase=='released' for button in machine.buttons.values())
                    assert all(value>=action_goal['release_ratio'] for value in before['button_ratios'].values())
            def publish_agent():
                if (legacy_lift is not None or pack_release is not None or numbered_button is not None) and inside_native_control:
                    return
                native=progress_native(env,total);local=local_outcome(env)
                measured=int(env.take_action_cnt[0])-source_start
                state=dict(status='ready',actions_executed=measured,native_before=before,native_now=native,
                           local_target_achieved=local,clock=clock_state(env))
                if action_goal:
                    nonlocal action_success,action_failed,water_lift_started,action_terminal
                    if numbered_button is not None and measured>len(action_observations):
                        manager,robots,anchor_tick,numbered=numbered_button
                        tick=int(env.sim._sim_step_counter)
                        assert measured==len(action_observations)+1 and tick-anchor_tick==measured*FRAMES_PER_CONTROL
                        frame=dict(joint_positions=numbered.positions(action_goal,s.capture_physics(env)[0]),
                                   eef={arm:plain(manager.get_real_endpose(robot,[0])[0]) for arm,robot in robots.items()})
                        assert int(env.sim._sim_step_counter)==tick,'Spring read advanced physics'
                        with (episode/'action_step_numbered_button_physics.jsonl').open('a') as stream:
                            stream.write(json.dumps(dict(control=measured,raw_tick=tick,frame=frame),allow_nan=False)+'\n')
                        action_observations.append({})
                        if action_terminal is None:
                            action_terminal=numbered.advance(action_goal,interaction_progress,frame,measured)
                            if action_terminal and action_terminal['success']:
                                action_success=action_terminal
                    elif pack_release is not None and measured>len(action_observations):
                        observer,anchor_tick,release=pack_release
                        tick=int(env.sim._sim_step_counter)
                        assert measured==len(action_observations)+1 and tick-anchor_tick==measured*FRAMES_PER_CONTROL
                        metric=release.observe_at_control(observer,tick,source_start+measured)
                        physics=release.capture(action_goal,s.capture_physics(env)[0])
                        if action_goal['kind']==release.TOOLBOX_KIND:
                            parser=env.reward_manager.func_parser
                            native=bool(parser.is_A_cover_B(dict(env_idx=0,label_A='toolbox',label_B=action_goal['target'])))
                            physical=release.toolbox_measurement(action_goal,physics['target']['pose'],physics['box']['pose'])
                            assert native==physical['covered'],'Live native toolbox containment differs'
                            physics['native_toolbox_coverage']=native
                        if action_goal['kind']==release.COVER_KIND and action_goal['supports']:
                            block,=action_goal['supports']
                            parser=env.reward_manager.func_parser
                            native=bool(parser.is_A_cover_B(dict(env_idx=0,label_A=action_goal['target'],label_B=block['label'])))
                            assert native==release.cover_measurement(action_goal,physics)['covered'],'Live native cup coverage differs'
                            physics['native_cup_coverage']=native
                        if action_goal['kind']==release.DIGIT_PAD_KIND:
                            parser=env.reward_manager.func_parser
                            target=action_goal['target']
                            native_xy=bool(parser.is_AB_xy_distance_within_threshold(dict(
                                env_idx=0,label_A=target,label_B=action_goal['pad'],threshold=action_goal['native_xy_m'])))
                            native_axes=[bool(parser.is_axis_aligned(dict(
                                env_idx=0,label_A=target,axis_A=axis,world_axis=axis,
                                align_threshold=action_goal['native_axis_deg']))) for axis in ([1,0,0],[0,1,0])]
                            _,centered,axes=release.digit_pad_alignment(action_goal,physics['target']['pose'])
                            assert (native_xy,native_axes)==(centered,axes),'Live native digit pad predicates differ'
                            physics['native_digit_pad_alignment']=[native_xy,*native_axes]
                        if action_goal['kind']==release.BOWL_KIND:
                            support,=action_goal['supports']
                            parser=env.reward_manager.func_parser
                            native=bool(parser.is_stacked(dict(env_idx=0,label_list=[support['label'],action_goal['target']],
                                xy_threshold=action_goal['native_xy_m'],z_threshold=None,in_order=True)))
                            assert native==release.bowl_alignment(action_goal,physics)[2],'Live native bowl alignment differs'
                            physics['native_bowl_alignment']=native
                        if action_goal['kind']==release.PUSH_T_KIND:
                            parser=env.reward_manager.func_parser
                            native=(
                                bool(parser.is_AB_xy_distance_within_threshold(dict(env_idx=0,label_A='t',label_B='target_t',
                                    threshold=action_goal['native_xy_m']))),
                                bool(parser.is_qpos_close(dict(env_idx=0,label_A='t',label_B='target_t',
                                    dis_threshold=action_goal['native_rotation_deg']))),
                                bool(parser.is_lift(dict(env_idx=0,label='t',z_threshold=action_goal['native_max_rise_m']))))
                            pose=release.t_slide_pose(action_goal,physics['target']['pose'])
                            assert native==(pose['xy_error_m']<action_goal['native_xy_m'],
                                pose['rotation_error_deg']<action_goal['native_rotation_deg'],
                                pose['z_rise_m']>action_goal['native_max_rise_m']), 'Live T block predicates differ'
                            physics['native_t_alignment']=list(native)
                        assert int(env.sim._sim_step_counter)==tick,'Release evidence read advanced physics'
                        with (episode/'action_step_release_physics.jsonl').open('a') as stream:
                            stream.write(json.dumps(dict(control=measured,raw_tick=tick,physics=physics),allow_nan=False)+'\n')
                        action_observations.append({})
                        action_target_poses.append(physics['target']['pose'])
                        if action_terminal is None:
                            action_terminal=release.advance(action_goal,interaction_progress,metric,physics,measured)
                            if action_terminal and action_terminal['success']:
                                action_success=action_terminal
                    elif legacy_lift is not None and measured>len(action_observations):
                        assert measured==len(action_observations)+1,'Legacy control boundary drift'
                        observer,lm,target,anchor_tick,legacy_readback=legacy_lift
                        tick=int(env.sim._sim_step_counter)
                        assert tick-anchor_tick==measured*FRAMES_PER_CONTROL,'Legacy force clock drift'
                        contacts,_=observer.sampler.sample(0)
                        pairs={arm:plain(contacts[arm+'_arm'][target]) for arm in ('left','right')}
                        pos,rot=lm.get_instance_pose(0,relative=True,inst_name=target)
                        pose=plain(pos)+plain(rot)
                        held,first=legacy_readback(action_goal,pairs,pose,observer.config,measured,
                                                  tick-anchor_tick,(tick-anchor_tick)*observer.dt)
                        assert int(env.sim._sim_step_counter)==tick,'Force read advanced physics'
                        action_observations.append({action_goal['target']:held} if held else {})
                        action_target_poses.append(pose)
                        if action_success is None:
                            action_success=first
                    elif legacy_lift is None and pack_release is None and numbered_button is None and measured>len(action_observations):
                        assert measured==len(action_observations)+1,'Action control boundary drift'
                        samples=list(machine.history)[-FRAMES_PER_CONTROL:]
                        assert len(samples)==FRAMES_PER_CONTROL
                        hold={}
                        for j,row in enumerate(samples):
                            if action_goal['kind']!='grasp_and_lift':
                                if action_terminal is None:
                                    scorer,keys=(advance_button_cycle,('button_ratios','released')) if action_goal['kind']=='button_press_release' else (
                                        advance_lid_close,('laptop_angle_deg','lid_released'))
                                    frame=dict(time=row['time'],poses=row['poses'],derived={k:row[k] for k in keys})
                                    action_terminal=scorer(action_goal,interaction_progress,frame,(measured-1)*FRAMES_PER_CONTROL+j)
                                    if action_terminal and action_terminal['success']:
                                        action_success=action_terminal
                                continue
                            water=action_goal.get('water_cup')
                            keys=('held_by','supported','cup_tilt_deg','liquid') if water else ('held_by','supported')
                            derived={k:row[k] for k in keys}
                            outcome=lift_readback(action_goal,dict(poses=row['poses'],derived=derived))
                            if water:
                                water_lift_started |= outcome['rise_m'] >= water['carry_constraints_start_m']-1e-9
                                action_failed |= water_lift_started and outcome['violates_carry_constraints']
                            hold.update({k:v for k,v in derived['held_by'].items() if v in ('left','right')})
                            if outcome['success'] and not action_failed and action_success is None:
                                action_success=dict(outcome,control=measured,time=row['time'],
                                                    physics_row=(measured-1)*FRAMES_PER_CONTROL+j+1)
                        action_observations.append(hold)
                        action_target_poses.append(samples[-1]['poses'][action_goal['target']])
                    state['action_step']=dict(success=action_success,held_by_control=action_observations,
                                              target_pose_by_control=action_target_poses)
                    if action_goal['kind']!='grasp_and_lift':
                        state['action_step'].update(terminal=action_terminal,
                            attempted=bool(interaction_progress.get('pressed') or interaction_progress.get('contact')
                                           or interaction_progress.get('attempted')))
                save(episode/'agent_state.json',state)
            def action(*args,**kwargs):
                nonlocal inside_native_control
                if int(env.take_action_cnt[0])-source_start>=250:raise RuntimeError('preregistered replay control budget exhausted')
                inside_native_control=True
                try:
                    value=take(*args,**kwargs)
                finally:
                    inside_native_control=False
                publish_agent()
                return value
            env.take_action_batch=action;legacy_publish['callback']=publish_agent;publish_agent()
            return False
        limit=int(os.environ.get(s.STEPS,'0')) or s.covered_steps(os.environ[s.PLAN])
        actions=(s.replay_actions(os.environ[s.SOURCE],manifest['step'],limit) if mode=='replay'
                 else list(s.plan_actions(os.environ[s.PLAN]))[:limit])
        frames={};clocks=[];physics={};states20=[];executed=0;ended=False
        for key,value in s.capture_physics(env)[0].items():physics[key]=[value]
        # No extra physical step. Render only; record both clock and state around camera refresh.
        pre_render=s.capture_physics(env)[0]
        env.sim.sim.render()
        post_render=s.capture_physics(env)[0]
        save(episode/'render_t0_invariance.json',dict(changed_keys=[k for k in pre_render if not np.array_equal(pre_render[k],post_render.get(k))],before_clock=clock_state(env)))
        for key,image in s._frames(env).items():frames[key]=[np.asarray(image,dtype=np.uint8)]
        if os.environ.get('PYRUALEAN_REPLAY_CAPTURE_HISTORY')=='1':states20.append(env._decision_replay_last_ee20.copy())
        clocks.append(clock_state(env))
        for action in actions:
            env.take_action_batch([action]);executed+=1
            for key,image in s._frames(env).items():frames.setdefault(key,[]).append(np.asarray(image,dtype=np.uint8))
            if os.environ.get('PYRUALEAN_REPLAY_CAPTURE_HISTORY')=='1':states20.append(env._decision_replay_last_ee20.copy())
            for key,value in s.capture_physics(env)[0].items():physics.setdefault(key,[]).append(value)
            clocks.append(clock_state(env))
            if env.is_episode_end():ended=True;break
        after=progress_native(env,total)
        if frames:np.savez_compressed(episode/'branch_frames.npz',**{k:np.stack(v) for k,v in frames.items()})
        np.savez_compressed(episode/'branch_physics.npz',**{k:np.stack(v) for k,v in physics.items()})
        if states20:
            assert len(states20)==executed+1
            np.save(episode/'branch_state20.npy',np.stack(states20))
        save(episode/'branch_frame_clocks.json',clocks)
        local=local_outcome(env)
        save(episode/'branch_result.json',dict(status='completed',mode=mode,actions_available=len(actions),actions_executed=executed,
            window_steps=limit,episode_end=ended,raw_native_success=bool(env.success[0]),native_before=before,native_after=after,
            local_stage_delta=after['completed_check_stages']-before['completed_check_stages'],
            frames={k:len(v) for k,v in frames.items()},snapshot=folder,restore_usable=report['usable'],
            local_target_achieved=local,
            qualification='requires_offline_readback_clock_and_trajectory_audit',source_episode=os.environ[s.SOURCE]))
        if machine is not None:
            provider.stream.close()
            if env.task_id=='hold_water_mug':provider.particles.close()
        return True
    def guarded(env,episode,warning):
        try:
            if os.environ.get(s.MODE)=='resident':
                from replay_resident_v1 import run
                return run(env,Path(episode),s,branch,warning)
            if os.environ.get(s.MODE)=='qualify':
                root=Path(episode)
                for label,mode,steps in [('source_replay_1','replay',1),('A0_repeat1','plan',None),('A0_repeat2','plan',None)]:
                    folder=root/label;folder.mkdir()
                    os.environ[s.MODE]=mode
                    if steps:os.environ[s.STEPS]=str(steps)
                    else:os.environ.pop(s.STEPS,None)
                    branch(env,folder,warning)
                    result=json.loads((folder/'branch_result.json').read_text())
                    if result['status']!='completed':raise RuntimeError((label,result))
                save(root/'branch_result.json',dict(status='completed',mode='qualification_bundle',subbranches=['source_replay_1','A0_repeat1','A0_repeat2'],actual_policy_calls=0))
                return True
            return branch(env,episode,warning)
        except Exception as e:
            save(Path(episode)/'branch_result.json',dict(status='engineering_error',exception=repr(e),traceback=traceback.format_exc(),actual_policy_calls=0))
            return True
    live.run_branch=guarded
