"""OOD admission adapter: index cross-check, reproduced-factor gate, ID validation on a projection."""
import json
import sys
import types

import pytest

from pyrualean_forecast import inputs


def setup(tmp_path, monkeypatch, **override):
    tmp_path.mkdir(parents=True, exist_ok=True)
    data = tmp_path / 'dataset'; data.mkdir()
    member = dict(task='push_T', case_id='V3', family='V', source_episode_id='ep:1', instruction='push the T', source_hdf5='/x/ep.hdf5')
    (data / 'EVALUATION_INDEX.json').write_text(json.dumps(dict(members=[member, dict(member, family='ID', case_id='ID1')])))
    case = dict(schema=inputs.OOD_SCHEMA, family='V', case_id='V3', task='push_T', case_key='push_T_V3', source_episode_id='ep:1',
                instruction='push the T', evaluation_source_hdf5='/x/ep.hdf5', route='native_layout',
                ood_factor=dict(axis='camera_up', reproduced=True, mechanism='runtime camera'))
    case.update(override)
    spec = tmp_path / 'push_T_V3.json'; spec.write_text(json.dumps(case))
    seen = []
    fake = types.ModuleType('pyrualean_full.dataset_inputs')
    fake.read = lambda p: json.loads(open(p).read())

    def legacy(p):
        c = json.loads(open(p).read()); seen.append((c['schema'], c['family']))
        if c['schema'] != 'pyrualean.evaluation24_id_input.v1' or c['family'] != 'ID':
            raise ValueError('ID only')
        return c
    fake.validate_spec = legacy
    pkg = types.ModuleType('pyrualean_full'); pkg.dataset_inputs = fake
    monkeypatch.setitem(sys.modules, 'pyrualean_full', pkg); monkeypatch.setitem(sys.modules, 'pyrualean_full.dataset_inputs', fake)
    monkeypatch.setattr(inputs, 'DATASET', data)
    return spec, seen


def test_ood_spec_is_admitted_through_the_id_checks_on_a_projection(tmp_path, monkeypatch):
    spec, seen = setup(tmp_path, monkeypatch)
    case = inputs.validate_spec(spec)
    assert seen == [('pyrualean.evaluation24_id_input.v1', 'ID')]                   # the legacy checks ran on the projection
    assert case['schema'] == inputs.OOD_SCHEMA and case['family'] == 'V' and case['ood_factor']['axis'] == 'camera_up'
    assert json.loads(spec.read_text())['family'] == 'V'                            # the spec file itself is untouched


def test_unreproduced_factor_and_index_mismatch_are_refused(tmp_path, monkeypatch):
    spec, _ = setup(tmp_path / 'a', monkeypatch, ood_factor=dict(axis='lighting', reproduced=False, mechanism='live-stage edit'))
    with pytest.raises(ValueError, match='not reproduced'):
        inputs.validate_spec(spec)
    spec, _ = setup(tmp_path / 'b', monkeypatch, instruction='a different instruction')
    with pytest.raises(ValueError, match='differs from its EVALUATION_INDEX member'):
        inputs.validate_spec(spec)


def test_id_specs_still_take_the_id_path(tmp_path, monkeypatch):
    spec, seen = setup(tmp_path, monkeypatch, schema='pyrualean.evaluation24_id_input.v1', family='ID')
    assert inputs.validate_spec(spec)['family'] == 'ID' and seen == [('pyrualean.evaluation24_id_input.v1', 'ID')]
