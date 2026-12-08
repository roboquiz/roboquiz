"""Restore the dataset's single-bottle fluid input before the policy starts.

pour6mm-20261108 (frozen copy of RoboDojo-pyrualean-full/pyrualean_full/dataset_pour.py; user decision 2026-11-08 evening):
the source initializer ``pour_single_fluid.canonical_fluid_start`` is reproduced call for call, with one change: the post-commit
stability check matches the cloud one-to-one within ``TOLERANCE_M`` = 6 mm instead of the 3 mm the data-generation machine (Pro6000)
was tuned on.  Complete one-to-one matching (no dropped point), the authored transform check, the restoration readback and the
``residual_ratio >= 0.98`` liquid-in-bottle check are unchanged.  When the check still fails, the post-commit displacement of
every particle is recorded in ``pour_initialization/canonical_fluid_failure.json`` before the same error is raised: such a case is
reported as not evaluable on that machine, never relaxed further.
"""
from pathlib import Path
import json

TOLERANCE_M = 0.006
SOURCE_TOLERANCE_M = 0.003
VERSION = 'pyrualean_full.dataset_pour.pour6mm_20261108'


def canonical_fluid_start(env, reference, tolerance_m=TOLERANCE_M):
    """``pour_single_fluid.canonical_fluid_start`` with the post-commit tolerance as a parameter (body otherwise identical)."""
    import numpy as np
    from pxr import Vt
    from robodojo_data_generation.pour_single_fluid import VERSION as FLUID_VERSION, fluid_object
    from robodojo_data_generation.pour_single_oracle import array
    from robodojo_data_generation.pour_language_fluid_initial import equivalent_cloud
    f = fluid_object(env); current = np.asarray(f.get_particle_positions()[0], np.float32)
    if reference is not None and reference["version"] != FLUID_VERSION: raise ValueError("wrong native single fluid reference version")
    p = current.copy() if reference is None else np.asarray(reference["positions_local_m"], np.float32)
    tr = dict(transform_position=array(f.init_pos).reshape(-1)[:3].tolist(), transform_rotation=array(f.init_ori).reshape(-1)[:4].tolist())
    if p.shape != current.shape or p.ndim != 2 or p.shape[1] != 3 or not len(p) or not np.isfinite(p).all(): raise ValueError("native wine count/shape changed")
    if reference is not None and any(not np.allclose(reference[k], v, rtol=0, atol=1e-7) for k, v in tr.items()): raise ValueError("single fluid authored transform changed")
    seed = dict(version=FLUID_VERSION, positions_local_m=p.tolist(), particle_count=len(p), **tr)
    f.set_particle_positions(p); f.point_instancer.GetVelocitiesAttr().Set(Vt.Vec3fArray.FromNumpy(np.zeros_like(p)))
    actual = np.asarray(f.get_particle_positions()[0], float)
    if not np.allclose(actual, p, rtol=0, atol=1e-7): raise ValueError("native initial cloud restoration not effective")
    env.sim_step(render=False)
    after = np.asarray(f.get_particle_positions()[0], float)
    same = equivalent_cloud(after, p, tolerance_m=tolerance_m)
    if not same["passed"]:
        error = ValueError("single canonical cloud unstable after commit")
        error.pour_cloud = (after, np.asarray(p, float))
        raise error
    return seed, dict(passed=True, version=FLUID_VERSION, unrecorded_commit_steps=1, post_step_stability=same, tolerance_m=tolerance_m,
                      source_tolerance_m=SOURCE_TOLERANCE_M, tolerance_version=VERSION)


def record_unstable_commit(after, target, root, error, tolerance_m=TOLERANCE_M):
    """Post-commit displacement of every particle and the one-to-one matching at several tolerances (diagnostic; never changes the outcome)."""
    try:
        import numpy as np
        from robodojo_data_generation.pour_language_fluid_initial import equivalent_cloud
        d = np.linalg.norm(after - target, axis=1); worst = np.argsort(-d)[:20]
        value = dict(error=str(error), tolerance_m=tolerance_m, source_tolerance_m=SOURCE_TOLERANCE_M, version=VERSION,
                     state='after the one documented commit step', particle_count=int(len(target)),
                     row_displacement_m=dict(max=float(d.max()), mean=float(d.mean()), p50=float(np.percentile(d, 50)), p90=float(np.percentile(d, 90)),
                                             p99=float(np.percentile(d, 99)), p999=float(np.percentile(d, 99.9))),
                     count_over_m={str(t): int((d > t).sum()) for t in (0.003, 0.0045, 0.006, 0.009, 0.012, 0.02)},
                     one_to_one={str(t): {k: v for k, v in equivalent_cloud(after, target, tolerance_m=t).items() if k != 'metric'}
                                 for t in (0.003, 0.0045, 0.006, 0.009)},
                     worst_particles=[dict(index=int(i), displacement_m=float(d[i]), reference_local_m=target[i].tolist(), actual_local_m=after[i].tolist())
                                      for i in worst],
                     verdict='not evaluable on this machine (unstable beyond the relaxed tolerance); not relaxed further')
    except Exception as exc:  # noqa: BLE001
        value = dict(error=str(error), diagnostic_error=f'{type(exc).__name__}: {exc}')
    (Path(root) / 'canonical_fluid_failure.json').write_text(json.dumps(value, indent=2) + '\n')


def initialize(env,case,out):
    from robodojo_data_generation.pour_single_oracle import particle_positions,statistics
    root=Path(out)/'pour_initialization';root.mkdir(exist_ok=False)
    reference=json.loads((Path(case['scene_directory'])/'canonical_fluid_start.json').read_text())['seed']
    try:
        seed,receipt=canonical_fluid_start(env,reference)
    except ValueError as error:
        if getattr(error, 'pour_cloud', None) is not None:
            record_unstable_commit(*error.pour_cloud, root, error)
        raise
    if not receipt['passed'] or seed['particle_count']!=reference['particle_count']:
        raise ValueError('Dataset canonical fluid restoration failed')
    initial=statistics(env)
    if initial['total_particle_count']!=reference['particle_count'] or initial['residual_ratio']<.98:
        raise ValueError('Initial native bottle liquid is incomplete')
    # The input restoration performs its one documented physics commit before
    # trial history begins. Native reward predicates and cadence stay unchanged.
    env.reward_manager.init_state()
    (root/'canonical_fluid_restoration.json').write_text(json.dumps(dict(
        seed=seed,readback=receipt,initial_statistics=initial,
        source_initializer='pour_single_fluid.canonical_fluid_start (reproduced; post-commit tolerance 6 mm, pour6mm-20261108)',
        task_predicates_unchanged=True,expert_controller_invoked=False),indent=2)+'\n')
    import numpy as np
    np.savez_compressed(root/'initial_particles.npz',particles_env=particle_positions(env))
    return dict(canonical_fluid_restored=True,particle_count=seed['particle_count'],
                unrecorded_pretrial_commit_steps=receipt['unrecorded_commit_steps'])
