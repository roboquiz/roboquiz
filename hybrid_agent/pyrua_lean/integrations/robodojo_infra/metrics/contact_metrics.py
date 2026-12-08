"""Contact forces and native action logging for every bench, installed by the harness (user decision 2026-11-09, option B).

Nothing in the case's source tree is edited and no success predicate, reward, score or instruction code is touched: the hooks only
author PhysX contact reporters, turn PhysX contact processing on (an output switch) and read contact-force matrices / robot state
after each native observation.  The policy's observation is not modified.  Any failure of this layer is recorded and the layer
switches itself off; it never changes the episode.

Vendored, unmodified unless stated, from roboexam ``track/t3-simulation-deployment`` commit 3ecf4f1e73647f7de5ec0feb8c25ae3d6c496dc7:
  * ``scene_object`` and ``ContactForceSampler``: ``env/observation_manager/obs_manager.py`` lines 252-411 (verbatim below);
  * ``roboexam_metrics/`` (sibling package): the committed ``Metrics/`` package (ArmTracker, actions.json, compute_metrics, ...).
Adapted: ``HarnessObserver`` = track3 ``Metrics.observer.ActionObserver`` without the reward-manager subtask sink / final reward
catalog (those belong to the newer reward manager and would change predicate evaluation) and without writing ``obs['metric']``.
Reporter authoring follows track3 ``rigid.py`` / ``task_env.py``: PhysxContactReportAPI (threshold 0) on every rigid body under
/World/envs, authored in ``BaseEnv._post_setup_scene`` (after scene_manager.initialize, before PhysX tensor views exist).
"""
import json
import os
import time
import traceback
from itertools import combinations
from pathlib import Path

import numpy as np

SCHEMA = 'pyrualean.contact_metrics.v1'
TRACK3_COMMIT = '3ecf4f1e73647f7de5ec0feb8c25ae3d6c496dc7'
STATE = dict(out=None, observer=None, disabled=None, authored=0, events=[])


def _log(kind, **values):
    row = dict(kind=kind, unix=time.time(), **values)
    STATE['events'].append(row)
    if STATE['out'] is not None:
        with (Path(STATE['out']) / 'contact_metrics_events.jsonl').open('a') as stream:
            stream.write(json.dumps(row, default=str) + '\n')


def _disable(where, exc):
    if STATE['disabled'] is None:
        STATE['disabled'] = dict(where=where, error=f'{type(exc).__name__}: {exc}', trace=traceback.format_exc()[-4000:])
        _log('disabled', **STATE['disabled'])


# --- verbatim from track3 3ecf4f1e env/observation_manager/obs_manager.py (lines 252-411) ---------------------------------------
def scene_object(layout_manager,idx,name,category=None):
    # Tables are fixtures, not members of get_objects()'s dynamic collections.
    if category=="table":
        obj=layout_manager.scene_manager._tables[idx]
        if obj is None or obj.instance_name!=name:
            raise ValueError("Table fixture identity mismatch: "+name)
        return obj
    return layout_manager.get_scene_object(idx,name)

class ContactForceSampler:
    """Read object-specific finger evidence for rigid, articulated and cloth objects.

    Rigid and articulated objects use PhysX contact-force matrices.  An
    articulation may own several rigid links; their filter columns are folded
    back into one object.  Particle cloth is not represented in PhysX's rigid
    contact tensor, so garments use the distance from the two finger world
    bounds to the live cloth vertices.  The different evidence type remains
    explicit in the log and is never reported in newtons.
    """

    def __init__(self,env,robots,candidates,geometry,support_objects,config=None):
        self.arms=list(robots);self.dt=float(env.sim.physics_dt);self.views={};self.support_views={}
        self.labels={i:list(v) for i,v in candidates.items()};self.filter_paths={};self.filter_indices={}
        self.garments={};self.finger_prims={}
        self.errors={};self.manifest={};self.support_objects=support_objects;self.config=config or {}
        try:
            import carb
            # Isaac Lab disables contact processing by default; match its ContactSensor.
            settings=carb.settings.get_settings()
            settings.set_bool("/physics/disableContactProcessing",False)
            if settings.get("/physics/disableContactProcessing"):
                raise RuntimeError("PhysX contact processing remains disabled")
            from isaacsim.core.api.sensors.rigid_contact_view import RigidContactView
            from isaacsim.core.utils.stage import get_current_stage
            from pxr import Usd,UsdGeom,UsdPhysics
            stage=get_current_stage()
            self.Usd=Usd;self.UsdGeom=UsdGeom;self.stage=stage
        except Exception as exc:
            self.errors={i:{"initialization":str(exc)} for i in candidates};return
        lm=env.scene_manager.layout_manager
        for idx,objects in candidates.items():
            paths=[];owners={};garments={};self.errors[idx]={}
            for label,item in objects.items():
                try:
                    name=item.get("inst_name") or lm.get_instance_name(idx,label)
                    obj=scene_object(lm,idx,name,item.get("category"))
                    record_type=item.get("record_type")
                    if record_type=="Garment":
                        if not hasattr(obj,"sample_mesh_vertices"):
                            raise ValueError("Garment has no live mesh-vertex adapter")
                        garments[label]=obj
                        continue
                    if record_type not in ("Rigid","Articulation"):
                        raise ValueError("Unsupported contact record type: "+str(record_type))
                    root=stage.GetPrimAtPath(str(obj.prim_path))
                    bodies=[p for p in Usd.PrimRange(root) if p.HasAPI(UsdPhysics.RigidBodyAPI)]
                    if not bodies:
                        raise ValueError("No rigid body found under object prim")
                    start=len(paths);paths.extend(str(p.GetPath()) for p in bodies)
                    owners[label]=list(range(start,len(paths)))
                except Exception as exc:self.errors[idx][label]=str(exc)
            self.filter_paths[idx]=paths;self.filter_indices[idx]=owners;self.garments[idx]=garments
            self.manifest[idx]={
                "objects":{
                    label:{"adapter":"rigid_contact_force","body_paths":[paths[k] for k in indices]}
                    for label,indices in owners.items()
                } | {
                    label:{"adapter":"garment_surface_geometry","mesh_prim_path":str(obj.mesh_prim_path)}
                    for label,obj in garments.items()
                },
                "fingers":{},"physics_dt_s":self.dt,"contact_processing_enabled":True,
            }
            for side,robot in robots.items():
                try:
                    entity=env.robot_manager.robot_key[env.robot_manager.robot_list.index(robot)]
                    root=stage.GetPrimAtPath(entity.root_physx_view.prim_paths[idx])
                    for link in geometry[robot.robot_name]:
                        found=[p for p in Usd.PrimRange(root) if p.GetName()==link and p.HasAPI(UsdPhysics.RigidBodyAPI)]
                        if len(found)!=1:raise ValueError("Nonunique finger "+link)
                        prim=found[0];path=str(prim.GetPath());self.finger_prims[idx,side,link]=prim
                        if paths:
                            view=RigidContactView(path,paths,name=f"metric_{idx}_{side}_{link}",
                                prepare_contact_sensors=(env.task_name != 'clear_keyboard_then_close_laptop'),disable_stablization=False)
                            view.initialize()
                            if not view.is_physics_handle_valid() or view.num_shapes<1 or view.num_filters!=len(paths):
                                raise ValueError("Contact view/filter mismatch")
                            self.views[idx,side,link]=view
                        self.manifest[idx]["fingers"][side+"."+link]=path
                except Exception as exc:self.errors[idx][side]=str(exc)
            for a,b in combinations(support_objects,2):
                try:
                    path_a=[paths[k] for k in owners[a]];path_b=[paths[k] for k in owners[b]]
                    if len(path_a)!=1 or len(path_b)!=1:raise ValueError("Support force requires single-body objects")
                    view=RigidContactView(path_a[0],path_b,name=f"support_{idx}_{a}_{b}",
                                          prepare_contact_sensors=(env.task_name != 'clear_keyboard_then_close_laptop'),disable_stablization=False)
                    view.initialize()
                    if not view.is_physics_handle_valid() or view.num_shapes<1 or view.num_filters!=1:
                        raise ValueError("Support force view invalid")
                    self.support_views[idx,a,b]=view
                except Exception as exc:self.errors[idx][a+":"+b]=str(exc)
            if not self.errors[idx]:self.errors.pop(idx)

    def matrix(self,view,count):
        v=view.get_contact_force_matrix(dt=self.dt)
        if v is None:raise ValueError("Contact matrix missing")
        if hasattr(v,"detach"):v=v.detach().cpu().numpy()
        a=np.asarray(v,dtype=float)
        if a.ndim!=3 or a.shape[1:]!=(count,3) or not np.isfinite(a).all():raise ValueError("Invalid contact matrix")
        return a

    def garment_pair(self,idx,side,obj):
        points=obj.sample_mesh_vertices()[0]
        points=np.asarray(points,dtype=float)
        if points.ndim!=2 or points.shape[1]<3 or not len(points) or not np.isfinite(points[:,:3]).all():
            raise ValueError("Invalid live garment vertices")
        bbox_cache=self.UsdGeom.BBoxCache(self.Usd.TimeCode.Default(),[self.UsdGeom.Tokens.default_],useExtentsHint=False)
        distances=[];vectors=[]
        prims=[p for (i,a,_),p in self.finger_prims.items() if (i,a)==(idx,side)]
        if len(prims)!=2:raise ValueError("Two finger bounds required for garment geometry")
        for prim in prims:
            box=bbox_cache.ComputeWorldBound(prim).ComputeAlignedBox()
            lo=np.asarray(box.GetMin(),dtype=float);hi=np.asarray(box.GetMax(),dtype=float)
            if lo.shape!=(3,) or hi.shape!=(3,) or not np.isfinite(lo).all() or not np.isfinite(hi).all():
                raise ValueError("Invalid finger world bound")
            delta=np.maximum(np.maximum(lo-points[:,:3],points[:,:3]-hi),0.0)
            ds=np.linalg.norm(delta,axis=1);nearest=int(np.argmin(ds))
            center=(lo+hi)*0.5;vector=points[nearest,:3]-center
            distances.append(float(ds[nearest]));vectors.append(vector.tolist())
        return {"status":"available_geometric","evidence_type":"garment_surface_distance",
                "finger_surface_distances_m":distances,"finger_to_surface_vectors_m":vectors,
                "distance_reference":"live_cloth_vertices_to_finger_world_bounds"}

    def sample(self,idx):
        contacts={};support={}
        def unavailable(exc):
            return {"status":"unavailable","reason":str(exc),"finger_force_norms_n":None}
        for side in self.arms:
            contacts[side]={o:unavailable("No filtered sensor") for o in self.labels[idx]}
            if self.filter_paths[idx]:
                try:
                    matrices=[self.matrix(v,len(self.filter_paths[idx])) for (i,a,_),v in self.views.items() if (i,a)==(idx,side)]
                    if len(matrices)!=2:raise ValueError("Two measured finger views required")
                    for o,indices in self.filter_indices[idx].items():
                        values=[m[:,indices,:].reshape(-1,3) for m in matrices]
                        contacts[side][o]={"status":"available","evidence_type":"rigid_contact_force",
                                          "finger_force_norms_n":[float(np.linalg.norm(v,axis=1).sum()) for v in values],
                                          "finger_shape_force_vectors_n":[v.tolist() for v in values]}
                except Exception as exc:
                    for o in self.filter_indices[idx]:contacts[side][o]=unavailable(exc)
            for o,obj in self.garments[idx].items():
                try:contacts[side][o]=self.garment_pair(idx,side,obj)
                except Exception as exc:contacts[side][o]=unavailable(exc)
        for a,b in combinations(self.support_objects,2):
            try:
                m=self.matrix(self.support_views[idx,a,b],1)
                pair={"status":"available","force_norm_n":float(np.linalg.norm(m[:,0,:],axis=1).sum()),
                      "shape_force_vectors_n":m[:,0,:].tolist()}
            except Exception as exc:pair={"status":"unavailable","force_norm_n":None,"reason":str(exc)}
            support.setdefault(a,{})[b]=pair
        return contacts,support
# --- end of verbatim block ---------------------------------------------------------------------------------------------------------


def _observer_class():
    from .roboexam_metrics.observer import ActionObserver, ArmTracker, available_prefix, object_id
    from .roboexam_metrics.timing import optional_span

    class HarnessObserver(ActionObserver):
        """track3 ActionObserver without the reward-manager sink (predicates untouched) and without obs['metric']."""

        def __init__(self, env, base):
            self.env = env
            self.timing = None
            self.config = json.loads((Path(__file__).parent / 'roboexam_metrics' / 'actions.json').read_text())
            self.start_tick = int(env.sim._sim_step_counter)
            self.dt = float(env.sim.physics_dt)
            self.last_tick = {}; self.cached = {}; self.files = {}; self.trackers = {}; self.robots = {}
            for robot in env.robot_manager.robot_list:
                if robot.type == 'target' and robot.ee_type == 'gripper':
                    self.robots[robot.arm_name] = robot
            lm = env.scene_manager.layout_manager
            self.candidates = {}
            for idx in env.get_running_env_idx_list():
                objects = {}; counts = {}
                for kind in ('Rigid', 'Articulation', 'Garment'):
                    for record in lm.get_layout_records(idx, kind):
                        name = record['inst_name']; category = record.get('category', 'unknown')
                        counts[category] = counts.get(category, 0) + 1
                        objects[name] = dict(object_id=object_id(category, counts[category]), inst_name=name, sim_name=name,
                                             layout_label=record.get('label'), record_type=kind, category=category)
                self.candidates[idx] = objects
            self.sampler = ContactForceSampler(env, self.robots, self.candidates, self.config['finger_links_by_robot'], [], self.config)
            base.mkdir(parents=True, exist_ok=True)
            for idx, objects in self.candidates.items():
                prefix = available_prefix(base, f"env{idx}_seed{env.env_seeds[idx]}")
                state = (base / (prefix + '.states.jsonl')).open('x', encoding='utf-8', buffering=1)
                events = (base / (prefix + '.actions.jsonl')).open('x', encoding='utf-8', buffering=1)
                self.files[idx] = (state, events)
                public = {v['object_id']: v for v in objects.values()}
                errors = {objects[n]['object_id']: r for n, r in self.sampler.errors.get(idx, {}).items() if n in objects}
                metadata = dict(kind='metadata', config=self.config, task=env.task_name, seed=int(env.env_seeds[idx]),
                                observation_hz=env.obs_manager.collect_freq, physics_dt_s=self.dt, candidates=public,
                                contact_errors=errors, frame='environment_local_translation_world_axes', quaternion='wxyz',
                                force='rigid/articulation: pair-filtered normal force N; garment: finger-surface geometry',
                                tip_definition='held object local axis vs world +Z; geometric tilt, not task failure',
                                harness=dict(schema=SCHEMA, track3_commit=TRACK3_COMMIT, reward_manager_sink=False,
                                             subtask_events='not recorded (predicate evaluation left native)'))
                for f in (state, events):
                    self.write(f, metadata, 'metrics_metadata_log_write_wall')
                self.trackers[idx] = {name: ArmTracker(self.config, name, lambda row, i=idx: self.write_event(i, row))
                                      for name in self.robots}
            _log('observer_started', base=str(base), candidates={i: len(o) for i, o in self.candidates.items()},
                 fingers={i: m.get('fingers') for i, m in self.sampler.manifest.items()}, contact_errors=self.sampler.errors)

        def sample(self, observations):
            # track3 sample() writes obs['metric'] for its own consumers; restore the policy's observation afterwards.
            before = {idx: ('metric' in obs, obs.get('metric')) for idx, obs in observations.items()}
            try:
                super().sample(observations)
            finally:
                for idx, (had, value) in before.items():
                    if had:
                        observations[idx]['metric'] = value
                    else:
                        observations[idx].pop('metric', None)

    return HarnessObserver


def install_classes(out):
    """Before create_eval_env: contact processing on after setup_physics; reporters before PhysX views; finish at close."""
    STATE['out'] = Path(out)
    os.environ.setdefault('ROBODOJO_ACTION_LOGGING', '1')
    from env.environment.base_env import BaseEnv
    native_setup, native_post, native_close = BaseEnv.setup_physics, BaseEnv._post_setup_scene, BaseEnv.close

    def setup_physics(self, *args, **kwargs):
        result = native_setup(self, *args, **kwargs)
        try:
            import carb.settings
            settings = carb.settings.get_settings()
            settings.set_bool('/physics/disableContactProcessing', False)
            _log('contact_processing', disabled=bool(settings.get('/physics/disableContactProcessing')))
        except Exception as exc:  # noqa: BLE001 - logging never changes the episode
            _disable('setup_physics', exc)
        return result

    def post_setup_scene(self, sim, *args, **kwargs):
        if STATE['disabled'] is None:
            try:
                import omni.usd
                from pxr import PhysxSchema, Usd, UsdPhysics
                stage = omni.usd.get_context().get_stage()
                count = 0
                for env_idx in range(int(getattr(self, 'num_envs', 1))):
                    root = stage.GetPrimAtPath(f'/World/envs/env_{env_idx}')
                    if not root:
                        continue
                    for prim in Usd.PrimRange(root):
                        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                            PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr().Set(0.0); count += 1
                STATE['authored'] += count
                _log('contact_reporters_authored', rigid_bodies=count)
            except Exception as exc:  # noqa: BLE001
                _disable('post_setup_scene', exc)
        return native_post(self, sim, *args, **kwargs)

    def close(self, *args, **kwargs):
        finish(complete=True)
        return native_close(self, *args, **kwargs)

    BaseEnv.setup_physics, BaseEnv._post_setup_scene, BaseEnv.close = setup_physics, post_setup_scene, close
    _log('installed', track3_commit=TRACK3_COMMIT, action_log_dir=str(Path(out) / 'Metrics'))


def finish(complete=False):
    observer, STATE['observer'] = STATE['observer'], None
    if observer is None:
        return
    try:
        observer.finish(None, complete)
        _log('observer_finished', complete=complete)
    except Exception as exc:  # noqa: BLE001
        _disable('finish', exc)


def attach(env, out):
    """After create_eval_env: start the observer after every reset; sample after every native observation batch."""
    native_reset, native_obs = env.reset, env.get_obs_batch
    base = Path(out) / 'Metrics'

    def reset(*args, **kwargs):
        result = native_reset(*args, **kwargs)
        finish(complete=False)
        if STATE['disabled'] is None:
            try:
                STATE['observer'] = _observer_class()(env, base)
            except Exception as exc:  # noqa: BLE001
                _disable('observer_start', exc)
        return result

    def get_obs_batch(*args, **kwargs):
        data = native_obs(*args, **kwargs)
        observer = STATE['observer']
        if observer is not None and STATE['disabled'] is None:
            try:
                observer.sample({int(item['env_idx']): item for item in data})
            except Exception as exc:  # noqa: BLE001
                _disable('sample', exc); STATE['observer'] = None
        return data

    env.reset, env.get_obs_batch = reset, get_obs_batch
    _log('attached')
