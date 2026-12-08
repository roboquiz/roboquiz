"""scene_states v2 (v15 change A; switch PYRUALEAN_SCENE_STATES_V2=1, default off).

Adds to every v1 row, under new keys only (every v1 field keeps its name and meaning, so anchor_scene_row and other readers are unchanged):
  * ``articulations``: per Articulation object, joint_names / joint_positions / joint_velocities and joint_ratio
    = (position - lower) / (upper - lower), the same formula as the native ``is_joint_position_{above,below}_ratio`` predicates;
  * ``velocities``: per Rigid / Dynamic object, linear and angular velocity (needed by snapshot restore as well);
  * ``fluids``: per Fluid object, a particle summary (count, centroid, axis-aligned bounds, sha256 of the float32 position array) and
    the number of particles inside each other object's axis-aligned layout bounds.  This is an independent count from getters
    (``get_particle_positions``, ``get_instance_bbox_vertices``); no predicate is evaluated.  The full particle array is not written
    to rows (snapshots keep it).
Reads only.  Every read is timed; when the fluid summary costs more than FLUID_BUDGET_MS per row it is taken every N rows instead,
and the change is written as a ``metadata_update`` line.
"""
import hashlib
import os
import time

import numpy as np

VERSION = 'scene_states_v2'
TYPES = ('Rigid', 'Dynamic', 'Articulation', 'Fluid')
CONTAINER_TYPES = ('Rigid', 'Dynamic', 'Geometry', 'Articulation')
FLUID_BUDGET_MS = 5.0
FLUID_SLOW_EVERY = 5
SWITCH = 'PYRUALEAN_SCENE_STATES_V2'


def enabled():
    return os.environ.get(SWITCH) == '1'


def _list(value):
    if hasattr(value, 'detach'):
        value = value.detach().cpu()
    if hasattr(value, 'tolist'):
        value = value.tolist()
    return value


def candidates(env):
    layout = env.scene_manager.layout_manager
    rows = []
    for kind, records in getattr(layout, 'object_records_by_type', {}).items():
        if kind not in TYPES + CONTAINER_TYPES:
            continue
        for record in records.layout_records_by_env[0]:
            rows.append(dict(object_id=record['inst_name'], layout_label=record.get('label'), type=kind))
    return rows


def articulation_state(obj):
    names = list(obj.dof_names)
    position = [float(x) for x in np.asarray(_list(obj.get_joint_positions()), dtype=float).reshape(-1)]
    velocity = [float(x) for x in np.asarray(_list(obj.get_joint_velocities()), dtype=float).reshape(-1)]
    lower = np.asarray(_list(obj.lower_joint_positions), dtype=float).reshape(-1)
    upper = np.asarray(_list(obj.upper_joint_positions), dtype=float).reshape(-1)
    ratio = [None if upper[i] == lower[i] else float((position[i] - lower[i]) / (upper[i] - lower[i])) for i in range(len(names))]
    return dict(joint_names=names, joint_positions=position, joint_velocities=velocity, joint_ratio=ratio,
                joint_lower=[float(x) for x in lower], joint_upper=[float(x) for x in upper])


def rigid_velocity(obj):
    return dict(linear_velocity=[float(x) for x in np.asarray(_list(obj.get_linear_velocity()), dtype=float).reshape(-1)[:3]],
                angular_velocity=[float(x) for x in np.asarray(_list(obj.get_angular_velocity()), dtype=float).reshape(-1)[:3]])


def particle_array(obj):
    value = obj.get_particle_positions()
    positions = value[0] if isinstance(value, tuple) else value
    return np.asarray(positions, dtype=np.float32).reshape(-1, 3)


def bounds(layout, name):
    vertices = np.asarray(_list(layout.get_instance_bbox_vertices(inst_name=name, env_idx=0)), dtype=float).reshape(-1, 3)
    return vertices.min(axis=0), vertices.max(axis=0)


def fluid_summary(points, containers):
    if not len(points):
        return dict(count=0, centroid=None, bounds_min=None, bounds_max=None, sha256=None, inside={})
    inside = {}
    for name, (lo, hi) in containers.items():
        inside[name] = int(np.all((points >= lo) & (points <= hi), axis=1).sum())
    return dict(count=int(len(points)), centroid=[float(x) for x in points.mean(axis=0)],
                bounds_min=[float(x) for x in points.min(axis=0)], bounds_max=[float(x) for x in points.max(axis=0)],
                sha256=hashlib.sha256(np.ascontiguousarray(points, dtype=np.float32).tobytes()).hexdigest(), inside=inside)


class Extras:
    """The v2 additions for one environment; rows call ``read(row_index)``."""

    def __init__(self, env):
        self.env = env
        self.layout = env.scene_manager.layout_manager
        self.candidates = candidates(env)
        self.fluid_every = 1
        self.fluid_ms = []
        self.rows = 0

    def metadata(self):
        return dict(version=VERSION, v2_candidates=self.candidates, v2_fields=dict(
            articulations='per Articulation object: joint_names, joint_positions, joint_velocities, joint_ratio ((p-lower)/(upper-lower), '
                          'as the native is_joint_position_*_ratio predicates), joint_lower, joint_upper',
            velocities='per Rigid / Dynamic object: linear_velocity, angular_velocity (simulator getters)',
            fluids='per Fluid object: count, centroid, bounds_min/max, sha256 (float32 positions), inside = particles within each other '
                   "object's axis-aligned layout bounds (independent count; no predicate call); every fluid_every rows",
            v2_read_ms='wall time of the v2 additions in this row'), fluid_every=self.fluid_every, fluid_budget_ms=FLUID_BUDGET_MS)

    def read(self, journal_warning):
        started = time.perf_counter()
        articulations, velocities, fluids = {}, {}, {}
        containers = None
        for item in self.candidates:
            name, kind = item['object_id'], item['type']
            try:
                if kind == 'Articulation':
                    articulations[name] = articulation_state(self.layout.get_scene_object(0, name))
                elif kind in ('Rigid', 'Dynamic'):
                    velocities[name] = rigid_velocity(self.layout.get_scene_object(0, name))
                elif kind == 'Fluid' and self.rows % self.fluid_every == 0:
                    fluid_started = time.perf_counter()
                    if containers is None:
                        containers = {}
                        for other in self.candidates:
                            if other['type'] in CONTAINER_TYPES:
                                try:
                                    containers[other['object_id']] = bounds(self.layout, other['object_id'])
                                except Exception:
                                    pass
                    fluids[name] = fluid_summary(particle_array(self.layout.get_scene_object(0, name)), containers)
                    self.fluid_ms.append((time.perf_counter() - fluid_started) * 1000.0)
            except Exception as error:   # noqa: BLE001 - a missing getter is recorded, never fatal
                target = articulations if kind == 'Articulation' else velocities if kind in ('Rigid', 'Dynamic') else fluids
                target[name] = dict(missing=type(error).__name__, message=str(error)[:200])
                journal_warning(error)
        update = None
        if self.fluid_every == 1 and len(self.fluid_ms) >= 5 and sorted(self.fluid_ms)[len(self.fluid_ms) // 2] > FLUID_BUDGET_MS:
            self.fluid_every = FLUID_SLOW_EVERY
            update = dict(kind='metadata_update', version=VERSION, fluid_every=self.fluid_every,
                          reason=f'median fluid summary {sorted(self.fluid_ms)[len(self.fluid_ms) // 2]:.2f} ms > {FLUID_BUDGET_MS} ms')
        self.rows += 1
        return dict(articulations=articulations, velocities=velocities, fluids=fluids,
                    v2_read_ms=(time.perf_counter() - started) * 1000.0), update
