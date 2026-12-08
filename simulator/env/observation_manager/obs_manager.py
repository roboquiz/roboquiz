from copy import deepcopy
from itertools import combinations
import time
from typing import List

import numpy as np

from env.description_manager.desc_manager import DescManager
from Metrics.timing import optional_span


class ObsManager:
    ANNOTATORS_TO_COLLECT = {
        "rgb": "color",
        "depth": "depth",
        "distance_to_image_plane": "distance_to_image_plane",
    }

    def __init__(
        self,
        obs_config,
        num_envs,
        dt,
        task_name,
        description_cfg,
        seeds_per_env: List[int] = None,
    ):
        self.obs_config = obs_config
        self.num_envs = num_envs
        self.dt = dt
        self.task_name = task_name
        self.description_cfg = description_cfg
        self.desc_manager = DescManager(
            num_envs=self.num_envs,
            description_cfg=self.description_cfg,
            desc_type="seen",
            seeds_per_env=seeds_per_env,
        )
        self.robot_cfg = obs_config.get("robot", {})
        self.collect_freq = self.obs_config.get("collect_freq", 0)
        # Frames the SDG dispatcher must deliver after the physics step before
        # images are read. One is exact with the zero-delay Kit settings that
        # the entrypoints enable; render_sync adds one more if they are absent.
        self.capture_render_passes = int(self.obs_config.get("capture_render_passes", 1))
        self.capture_render_max_passes = int(self.obs_config.get("capture_render_max_passes", 16))
        if self.collect_freq > 0:
            self.collect_interval = 1.0 / (self.dt * self.collect_freq)
        else:
            self.collect_interval = 0.0
        if not self.collect_interval.is_integer():
            raise ValueError("Collect Interval must be integer!")
        vision_cfg = self.obs_config.get("vision", {})
        self.collect_approximate_depth = vision_cfg.get("approximate_depth", True)
        self.collect_depth = vision_cfg.get("depth", False)
        self.collect_intrinsic_matrix = vision_cfg.get("intrinsic_matrix", False)
        self.collect_extrinsic_matrix = vision_cfg.get("extrinsic_matrix", False)
        self.collect_shape = vision_cfg.get("shape", True)

    def initialize(self, env):
        self.env = env
        if hasattr(env, "robot_manager"):
            self.robot_manager = env.robot_manager
        else:
            self.robot_manager = None
        if hasattr(env, "capture_manager"):
            self.capture_manager = env.capture_manager
        else:
            self.capture_manager = None
        if hasattr(env, "camera_manager"):
            self.camera_manager = env.camera_manager
        else:
            self.camera_manager = None

        self.initialize_instruction()

    def initialize_instruction(self):
        self.desc_manager.initialize(self.env)
        self.instruction = self.desc_manager.get_one_description()

    def reset(self):
        action_observer = getattr(self, "action_observer", None)
        if action_observer is not None:
            action_observer.finish(complete=False)
            self.action_observer = None
        self.desc_manager.reset()
        self.instruction = self.desc_manager.get_one_description()

    def render_for_capture(self):
        """Render until the camera buffers hold the current physics state.

        Call this instead of a bare ``env.render()`` right before ``get_obs``.
        """
        from env.camera_manager.capture.render_sync import wait_for_latest_cameras

        timing = getattr(self.env, "timing_recorder", None)
        with optional_span(timing, "observation_render_sync_wall"):
            wait_for_latest_cameras(
                self.env,
                capture_manager=self.capture_manager,
                min_passes=self.capture_render_passes,
                max_passes=self.capture_render_max_passes,
            )

    def get_obs(self, env_idx_list=None):  # batch
        observation_started = time.perf_counter_ns()
        timing = getattr(self.env, "timing_recorder", None)
        if env_idx_list is None:
            env_idx_list = range(self.num_envs)
        obs = dict()
        for env_idx in env_idx_list:
            obs[env_idx] = dict()
            obs[env_idx]["vision"] = dict()
            obs[env_idx]["state"] = dict()
            obs[env_idx]["action"] = dict()
            obs[env_idx]["data_format_version"] = "v1.0"
            obs[env_idx]["additional_info"] = {
                "frequency": self.collect_freq,
            }
            obs[env_idx]["instruction"] = self.instruction[env_idx]
        if self.camera_manager is not None and self.capture_manager is not None:
            try:
                camera_started = time.perf_counter_ns()
                data = self.capture_manager.step(env_ids=env_idx_list)
                if timing is not None:
                    timing.record("observation_camera_read_wall",
                                  time.perf_counter_ns() - camera_started,
                                  start_ns=camera_started)
                for ith in range(self.camera_manager.num_cams):
                    cam_data = data[ith]
                    for annotator_name, env_list in cam_data.items():
                        collect_name = self.ANNOTATORS_TO_COLLECT[annotator_name]
                        for idx, env_idx in enumerate(env_idx_list):
                            camera_name = self.camera_manager.camera_names[env_idx][ith]
                            if camera_name not in obs[env_idx]["vision"]:
                                obs[env_idx]["vision"][camera_name] = dict()
                            obs[env_idx]["vision"][camera_name][collect_name] = env_list[idx]["data"]

                            if annotator_name == "rgb":
                                obs[env_idx]["vision"][camera_name][collect_name] = obs[env_idx]["vision"][camera_name][
                                    collect_name
                                ][:, :, :3]
                                if self.collect_shape:
                                    obs[env_idx]["vision"][camera_name]["shape"] = obs[env_idx]["vision"][camera_name][
                                        collect_name
                                    ].shape

            except Exception as e:
                import traceback

                stack_trace = traceback.format_exc()
                print(stack_trace)
                print("[get_obs] Camera observation capture failed.")
                raise e

            for env_idx in env_idx_list:
                for cam_data in obs[env_idx]["vision"].values():
                    if "distance_to_image_plane" in cam_data:
                        raw = cam_data.pop("distance_to_image_plane")
                        if hasattr(raw, "ndim") and raw.ndim >= 1 and raw.shape[-1] == 1:
                            raw = raw.squeeze(-1)
                        if self.collect_approximate_depth:
                            cam_data["approximate_depth"] = np.clip(raw * 1000, 0, 65535).astype(np.uint16)
                        if self.collect_depth:
                            cam_data["depth"] = raw.astype(np.float32)

            if self.collect_intrinsic_matrix or self.collect_extrinsic_matrix:
                for ith in range(self.camera_manager.num_cams):
                    for idx, env_idx in enumerate(env_idx_list):
                        camera_name = self.camera_manager.camera_names[env_idx][ith]
                        if self.collect_intrinsic_matrix:
                            obs[env_idx]["vision"][camera_name]["intrinsic_matrix"] = (
                                self.camera_manager.get_camera_intrinsics(ith, env_idx)
                            )
                        if self.collect_extrinsic_matrix:
                            obs[env_idx]["vision"][camera_name]["extrinsic_matrix"] = (
                                self.camera_manager.get_camera_extrinsics(ith, env_idx)
                            )

        robot_started = time.perf_counter_ns()
        if self.robot_manager is not None:
            try:
                for robot in self.robot_manager.robot_list:
                    if robot.type != "target":
                        continue
                    if self.robot_cfg["joint_states"]:
                        if robot.robot_type == "arm":
                            joints = self.robot_manager.get_joint(robot=robot, env_idx_list=env_idx_list)
                        for env_idx in env_idx_list:
                            if robot.robot_type == "arm":
                                obs[env_idx]["state"][f"{robot.arm_name}_joint_state"] = joints[env_idx]
                                obs[env_idx]["action"][f"{robot.arm_name}_joint_state"] = joints[env_idx]

                    if self.robot_cfg["world_ee_state"]:
                        endpose = self.robot_manager.get_real_endpose(robot=robot, env_idx_list=env_idx_list)
                        for env_idx in env_idx_list:
                            if self.robot_manager.target_arm_nums == 1:
                                obs[env_idx]["state"]["ee_pose"] = endpose[env_idx]
                            else:
                                name = robot.arm_name.split("_")[0]
                                obs[env_idx]["state"][f"{name}_ee_pose"] = endpose[env_idx]

                if hasattr(self.robot_manager, "control_manager"):
                    for env_idx in env_idx_list:
                        for (
                            key,
                            data,
                        ) in self.robot_manager.control_manager.prev_control[env_idx].items():
                            position = data["position"]
                            if key.endswith("ee_joint_state"):
                                end_effector_name = self.robot_manager.restore_name(deepcopy(key))
                                robot = self.robot_manager.get_robot_by_gripper_name(end_effector_name)
                                if robot.ee_type == "gripper":
                                    val = position[0]
                                    if robot.gripper_move["sign"] == 1:
                                        val = (val - robot.gripper_scale[0]) / (
                                            robot.gripper_scale[1] - robot.gripper_scale[0]
                                        )
                                    else:
                                        val = (robot.gripper_scale[1] - val) / (
                                            robot.gripper_scale[1] - robot.gripper_scale[0]
                                        )
                                    obs[env_idx]["action"][key] = [val]
                                    if self.robot_cfg["joint_states"]:
                                        obs[env_idx]["state"][key] = [val]
                                else:
                                    obs[env_idx]["action"][key] = position
                                    if self.robot_cfg["joint_states"]:
                                        obs[env_idx]["state"][key] = position

            except Exception as e:
                import traceback

                stack_trace = traceback.format_exc()
                print(stack_trace)
                print("[get_obs] Robot observation capture failed.")
                raise e
        if timing is not None:
            timing.record("observation_robot_read_wall",
                          time.perf_counter_ns() - robot_started,
                          start_ns=robot_started)
        action_observer = getattr(self, "action_observer", None)
        if action_observer is not None:
            with optional_span(timing, "metrics_log_update_wall"):
                action_observer.sample(obs)
        if timing is not None:
            timing.record("observation_read_total_wall",
                          time.perf_counter_ns() - observation_started,
                          start_ns=observation_started)
        return obs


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
