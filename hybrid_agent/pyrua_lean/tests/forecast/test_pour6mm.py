"""The pour6mm copy of dataset_pour: the source initializer with a 6 mm post-commit tolerance, the rest unchanged, failures recorded."""
import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

MODULE = Path(__file__).resolve().parents[2] / 'integrations' / 'robodojo_infra' / 'pour6mm' / 'dataset_pour.py'


def fake_modules(monkeypatch, shift_m, residual=1.0):
    vt = types.SimpleNamespace(Vec3fArray=types.SimpleNamespace(FromNumpy=lambda a: np.asarray(a)))
    monkeypatch.setitem(sys.modules, 'pxr', types.SimpleNamespace(Vt=vt))
    monkeypatch.setitem(sys.modules, 'robodojo_data_generation', types.ModuleType('robodojo_data_generation'))

    class Fluid:
        init_pos, init_ori = np.zeros(3), np.array([1.0, 0, 0, 0])

        def __init__(self):
            self.p = np.zeros((50, 3), np.float32); self.point_instancer = types.SimpleNamespace(GetVelocitiesAttr=lambda: types.SimpleNamespace(Set=lambda v: None))

        def get_particle_positions(self):
            return [self.p.copy()]

        def set_particle_positions(self, p):
            self.p = np.asarray(p, np.float32).copy()

    fluid = Fluid()
    single = types.ModuleType('robodojo_data_generation.pour_single_fluid'); single.VERSION = 'v'; single.fluid_object = lambda env: fluid
    oracle = types.ModuleType('robodojo_data_generation.pour_single_oracle'); oracle.array = np.asarray
    oracle.particle_positions = lambda env: fluid.p; oracle.statistics = lambda env: dict(total_particle_count=50, residual_ratio=residual)
    initial = types.ModuleType('robodojo_data_generation.pour_language_fluid_initial')
    initial.equivalent_cloud = lambda a, b, tolerance_m=.003: dict(passed=bool(np.abs(np.linalg.norm(a - b, axis=1)).max() <= tolerance_m),
                                                                    tolerance_m=tolerance_m, metric='fixture')
    for m in (single, oracle, initial):
        monkeypatch.setitem(sys.modules, m.__name__, m)

    class Env:
        reward_manager = types.SimpleNamespace(init_state=lambda: None)

        def sim_step(self, render=False):
            fluid.p[0, 2] += shift_m       # one particle moves by shift_m in the commit step
    return Env()


def load():
    spec = importlib.util.spec_from_file_location('pour6mm_dataset_pour', MODULE); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def case(tmp_path):
    scene = tmp_path / 'scene'; scene.mkdir()
    (scene / 'canonical_fluid_start.json').write_text(json.dumps(dict(seed=dict(version='v', positions_local_m=np.zeros((50, 3)).tolist(), particle_count=50,
                                                                                 transform_position=[0, 0, 0], transform_rotation=[1, 0, 0, 0]))))
    (tmp_path / 'ep').mkdir()            # the episode directory exists before the initializer runs
    return dict(scene_directory=str(scene))


def test_a_4mm_settling_passes_at_6mm_and_records_the_tolerance(tmp_path, monkeypatch):
    env = fake_modules(monkeypatch, 0.004); m = load()
    assert m.TOLERANCE_M == 0.006 and m.SOURCE_TOLERANCE_M == 0.003
    out = m.initialize(env, case(tmp_path), tmp_path / 'ep')
    rec = json.loads((tmp_path / 'ep' / 'pour_initialization' / 'canonical_fluid_restoration.json').read_text())
    assert out['canonical_fluid_restored'] and rec['readback']['tolerance_m'] == 0.006 and rec['readback']['source_tolerance_m'] == 0.003


def test_beyond_6mm_fails_with_the_displacement_recorded(tmp_path, monkeypatch):
    env = fake_modules(monkeypatch, 0.008); m = load()
    with pytest.raises(ValueError, match='single canonical cloud unstable after commit'):
        m.initialize(env, case(tmp_path), tmp_path / 'ep')
    rec = json.loads((tmp_path / 'ep' / 'pour_initialization' / 'canonical_fluid_failure.json').read_text())
    assert abs(rec['row_displacement_m']['max'] - 0.008) < 1e-6 and rec['count_over_m']['0.006'] == 1 and rec['worst_particles'][0]['index'] == 0
    assert rec['verdict'].startswith('not evaluable on this machine')


def test_the_liquid_in_bottle_check_is_unchanged(tmp_path, monkeypatch):
    env = fake_modules(monkeypatch, 0.001, residual=0.95); m = load()
    with pytest.raises(ValueError, match='Initial native bottle liquid is incomplete'):
        m.initialize(env, case(tmp_path), tmp_path / 'ep')
