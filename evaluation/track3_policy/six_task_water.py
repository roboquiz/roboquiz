# Adapted from benchmark2027 capture commit a2916ec67b85d19d05e9b244e5f09dfa0e79a3fd
"""B08 raw native PBD positions and physical cup contacts; no fluid attachment."""
class _NoopTiming:
    @staticmethod
    def call(_name, fn, *args, **kwargs):
        return fn(*args, **kwargs)
perf = _NoopTiming()

import hashlib,json
from pathlib import Path
import h5py
import numpy as np
from .six_task_contacts import MeasuredContacts,derive_contact_state
from .six_task_fluid import cup_tilt_deg,liquid_retention
SOURCE_ID="new7.physx_free_water_contacts.v6"

def particle_digest(points):
    a=np.asarray(points)
    if a.dtype!=np.dtype("float32") or a.ndim!=2 or a.shape[1]!=3 or not np.isfinite(a).all():
        raise ValueError("native particle evidence must preserve finitefloat32 positions")
    return perf.call("particle_SHA256",lambda:hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest())

def derive_water(raw,points,initial):
    if raw.get("source_id")!=SOURCE_ID or raw.get("valid") is not True:
        raise ValueError("missing real native PBD source")
    info=initial["fluid"];p=np.asarray(points)
    if p.shape!=(info["expected_particle_count"],3) or particle_digest(p)!=raw["particle_positions_sha256"]:
        raise ValueError("native water particle count or bytes differ")
    state=perf.call("contact_state_derivation",derive_contact_state,{**raw,"source_id":"new7.physx_filtered_contacts.v2"})
    M=np.asarray(raw["point_instancer_to_world"],float)
    if M.shape!=(4,4) or not np.isfinite(M).all():raise ValueError("invalid actual PointInstancer transform")
    world=(np.c_[np.asarray(p,float),np.ones(len(p))]@M)[:,:3]
    liquid=perf.call("liquid_state_derivation",liquid_retention,world,raw["cup_task_pose"],info["cup_interior"],
        info["expected_particle_count"],info["tolerance"])
    liquid.update(raw["native_fluid_binding"])
    state.update(cup_tilt_deg=cup_tilt_deg(raw["cup_task_pose"]),liquid=liquid)
    return state

class ParticleEvidence:
    """Every native point in every trial tick; native rows are not permanent particle IDs."""
    def __init__(self,path,count):
        self.path=Path(path);self.count=int(count)
        self.file=h5py.File(self.path,"x",libver="latest")
        self.file.attrs.update(schema_version="benchmark2027.native_particle_evidence.v1",
            source_id=SOURCE_ID,native_row_identity="USD PointInstancer row at this tick; no invented permanent IDs",
            all_points_preserved=True,closed=False)
        self.positions=self.file.create_dataset("positions_local_m",shape=(0,count,3),maxshape=(None,count,3),
            chunks=(1,count,3),dtype="float32",compression="gzip",compression_opts=4,shuffle=True)
        self.times=self.file.create_dataset("simulation_seconds",shape=(0,),maxshape=(None,),chunks=(128,),dtype="float64")
    def append(self,points,time):
        a=np.asarray(points);digest=particle_digest(a)
        if a.shape!=(self.count,3):raise ValueError("particle count changed")
        index=len(self.times)
        if abs(float(time)-index*.004)>1e-8:raise ValueError("raw particle clock is not250Hz from zero")
        perf.call("particle_HDF5_resize",self.positions.resize,index+1,axis=0);perf.call("particle_HDF5_resize",self.times.resize,index+1,axis=0)
        perf.call("particle_HDF5_gzip_write",self.positions.__setitem__,index,a);perf.call("particle_HDF5_clock_write",self.times.__setitem__,index,time)
        if index%50==0:perf.call("particle_HDF5_periodic_flush",self.file.flush)
        return index,digest
    def close(self):
        if self.file.id.valid:
            self.file.attrs["closed"]=True;self.file.flush();self.file.close()

class WaterContacts(MeasuredContacts):
    source_id=SOURCE_ID
    binding_filename="contact_binding.v6.json"
    def __init__(self,env,labels,output,initial):
        self.env=env;self.initial=initial;self.fluid=env.task_object(initial["fluid"]["label"])
        self.frame_time=None;self.last_points=None
        # IsaacLab SimulationContext explicitly disables CPU contact reporting;
        # its ContactSensor reenables this same observational switch.
        import carb.settings
        settings=carb.settings.get_settings();before=settings.get("/physics/disableContactProcessing")
        settings.set_bool("/physics/disableContactProcessing",False)
        after=settings.get("/physics/disableContactProcessing")
        if after is not False:raise ValueError("CPU contact reporting did not enable")
        destination=Path(output);destination.mkdir(parents=True,exist_ok=True)
        (destination/"cpu_contact_processing_readback.json").write_text(json.dumps(dict(
            setting="/physics/disableContactProcessing",before=before,after=after,
            scope="owned simulator process only; native IsaacLab ContactSensor observational switch",
            collision_or_solver_parameters_changed=False),indent=2)+"\n")
        super().__init__(env,(initial["fluid"]["cup"],),output)
        self.particles=ParticleEvidence(Path(output)/"particle_evidence.hdf5",initial["fluid"]["expected_particle_count"])
        self.derive=lambda raw:derive_water(raw,self.last_points,self.initial)
        binding=json.loads((self.output/self.binding_filename).read_text())
        binding.update(fluid_initial=initial["fluid"],particle_evidence_path=str(self.particles.path),
            particle_system_path=self.fluid.particle_system_path,
            positions_prim_path=str(self.fluid.point_instancer.GetPath()),
            native_dtype="float32",point_frame="actual live PointInstancer local",fluid_is_free_native_PBD=True)
        (self.output/self.binding_filename).write_text(json.dumps(binding,indent=2)+"\n")
    def read_raw(self):
        from pxr import UsdGeom
        raw=super().read_raw()
        self.last_points=np.asarray(perf.call("native_particle_readback",self.fluid.get_particle_positions)[0])
        digest=particle_digest(self.last_points)
        if self.calibrated:
            if self.frame_time is None:raise ValueError("trial particle sample lacks actual task clock")
            index,_=self.particles.append(self.last_points,self.frame_time)
        else:
            index=None
            p=self.output/"particle_calibration.npz"
            if not p.exists():
                with p.open("xb") as f:np.savez_compressed(f,positions_local_m=self.last_points)
        matrix=np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(self.fluid.point_instancer.GetPrim()))
        native=dict(particle_system_path=self.fluid.particle_system_path,
            positions_prim_path=str(self.fluid.point_instancer.GetPath()),independent_particle_system=True,
            particle_mass_kg=float(self.fluid.physics_cfg["new7_fluid"]["particle_mass_kg"]),
            readback_source="PhysX particle positions published to USD, transformed by live PointInstancer and cup poses")
        raw.update(particle_row=index,particle_positions_sha256=digest,point_instancer_to_world=matrix.tolist(),
            cup_task_pose=self.env.measured_poses(["cup"])["cup"],native_fluid_binding=native)
        return raw
    def calibrate_initial_support(self):
        raw=self.read_raw();state=self.derive(raw)
        from pxr import Usd,UsdPhysics,PhysxSchema
        from .six_task_contacts import array
        cup=self.env.task_object("cup")
        table=self.env.scene_manager._tables[0]
        root=cup.stage.GetPrimAtPath(table.prim_path)
        import carb.settings
        diagnostic=dict(cpu_contact_processing_disabled=carb.settings.get_settings().get("/physics/disableContactProcessing"),
            actual_mass_kg=float(cup.get_mass()),actual_sleep_threshold=float(cup.get_sleep_threshold()),
            table_root=table.prim_path,table_colliders=[str(p.GetPath()) for p in Usd.PrimRange(root)
            if p.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() is not False],
            cup_contact_reporter_present=cup.stage.GetPrimAtPath(cup.prim_path).HasAPI(PhysxSchema.PhysxContactReportAPI),
            unfiltered_cup_contact_force_world=array(self.views["cup"].get_net_contact_forces(dt=self.dt)).tolist(),
            filtered_table_pair=raw["objects"]["cup"]["table"],actual_cup_pose=raw["cup_task_pose"])
        (self.output/"contact_cpu_unfiltered_diagnosis.json").write_text(json.dumps(diagnostic,indent=2)+"\n")
        if state["supported"]["cup"]!="table":
            # Sleeping CPU PhysX bodies emit no active contact forces. Wake the
            # same body before tick0; do not change sleep thresholds or physics.
            import omni.physx
            from pxr import UsdUtils,PhysicsSchemaTools,Sdf
            cup=self.env.task_object("cup")
            before_pose=self.env.measured_poses(["cup"])["cup"]
            mass=float(cup.get_mass());threshold=float(cup.get_sleep_threshold())
            before_raw=raw;before_state=state
            self.output.joinpath("particle_calibration.npz").rename(self.output/"particle_calibration_before_wake.npz")
            stage_id=UsdUtils.StageCache.Get().GetId(cup.stage).ToLongInt()
            body=self.binding["cup"]["receivers"][0]
            omni.physx.get_physx_simulation_interface().wake_up(stage_id,PhysicsSchemaTools.sdfPathToInt(Sdf.Path(body)))
            for _ in range(3):self.env.sim_step(render=False)
            raw=self.read_raw();state=self.derive(raw)
            after_pose=self.env.measured_poses(["cup"])["cup"]
            unchanged=(mass==float(cup.get_mass()) and threshold==float(cup.get_sleep_threshold()))
            (self.output/"cpu_contact_wake_calibration.json").write_text(json.dumps(dict(
                before_raw=before_raw,before_state=before_state,after_raw=raw,after_state=state,
                actual_body_path=body,stage_id=stage_id,before_pose=before_pose,after_pose=after_pose,
                unchanged_mass_and_sleep_threshold=unchanged,pretrial_only=True,forces_or_poses_written=False),indent=2)+"\n")
            if not unchanged:raise ValueError("observational wake changed a frozen physical parameter")
        ok=(state["held_by"]["cup"] is None and state["released"]["cup"] is True
            and state["supported"]["cup"]=="table" and state["liquid"]["passed"] is True)
        (self.output/"contact_initial_calibration.json").write_text(json.dumps(dict(passed=ok,
            scope="real cup/table support, no grasp and all free native water points retained",raw=raw,derived=state),indent=2)+"\n")
        if not ok:raise ValueError("water/cup actual physical initial calibration failed")
        self.calibrated=True
    def __call__(self,env,frame):
        self.frame_time=float(frame["time"])
        return super().__call__(env,frame)
    def close(self):
        self.particles.close()
        super().close()
