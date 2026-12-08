"""Private, frozen case calibration for the established automatic ID24 flow.

This is prior scene calibration, never a human review of a new episode. It
supplies only semantic traits and observability decisions. Current poses,
geometry, camera evidence and native state still generate every answer.
"""
from __future__ import annotations

import copy
from pathlib import Path

from ..datapaths import contract, contracts_dir, pinned_file
from ..initial_scene import SceneFactMissing
from ..qualification import fullsnapshot_binding
from ..storage import file_sha, fingerprint, read_json
from .asset_geometry import compile_case_geometry, registry_path as asset_registry_path

PATH = contract('id24.case-calibration.v1.json')
# OOD24 tables are built the same way from assistant visual review of each
# OOD case's own zero-model reset, one frozen table per evaluation wave (e.g.
# the first three cases per family, then the rest). A wave never edits an
# earlier one, so receipts of finished runs stay verifiable. A case that is in
# no wave table has no calibration and fails closed. Every table must match the data package's MANIFEST.json.
OOD_DIR = contracts_dir()
OOD_TABLES = ('ood24.case-calibration.wave1.json', 'ood24.case-calibration.wave2.json')
OOD_PATH = OOD_DIR / 'ood24.case-calibration.unpinned.json'  # never shipped
SCHEMA = 'agentbench.id24.case-calibration.v1'


def _wave_ids(path, cache={}):
    stat = path.stat()
    key = (str(path), stat.st_mtime_ns, stat.st_size)
    if key not in cache:
        cache[key] = frozenset(r['case_id'] for r in read_json(path).get('cases', []))
    return cache[key]


def table_path(case):
    from .eval24_v3 import supplement_path
    from .manifest import OOD_RELEASE, release_of
    if release_of(case) != OOD_RELEASE:
        return supplement_path("case_calibration", case.get("case_id")) or PATH
    found = [OOD_DIR / name for name in sorted(OOD_TABLES)
             if (OOD_DIR / name).is_file() and case.get('case_id') in _wave_ids(OOD_DIR / name)]
    if len(found) > 1:
        raise ValueError('id24_case_calibration_case_in_two_waves')
    return found[0] if found else OOD_PATH
TRAITS = frozenset({'color', 'interior_color', 'shape', 'kind', 'garment_type',
                   'folding_state', 'opening_state', 'handle_visible'})
VIEWS = ('cam_head', 'cam_left_wrist', 'cam_right_wrist')


def case_calibration(case):
    """Load only the shipped table and exact source/asset-bound case row."""
    from .manifest import OOD_RELEASE, release_of
    ood = release_of(case) == OOD_RELEASE
    from .eval24_v3 import is_supplement
    path = table_path(case)
    supplement = is_supplement(path)
    if (ood and path.name not in OOD_TABLES) or not pinned_file(path):
        raise ValueError('id24_case_calibration_table_changed')
    data = read_json(path)
    count = len(data.get('cases', []))
    if (data.get('schema') != SCHEMA or data.get('private') is not True
        or len({r['case_id'] for r in data.get('cases', [])}) != count
        or (ood and (data.get('release') != OOD_RELEASE or not 0 < count <= 360))
        or (not ood and supplement and {r['case_id'] for r in data['cases']} != set(data.get('v3_members', {})))
        or (not ood and not supplement and (count != 120 or sum(len(r['excluded_questions']) for r in data['cases']) != 13))):
        raise ValueError('id24_case_calibration_catalog_invalid')
    found = [r for r in data['cases'] if r['case_id'] == case['case_id']]
    if len(found) != 1:
        raise ValueError('id24_case_calibration_missing')
    row = found[0]
    expected_assets = compile_case_geometry(case)['receipt']
    expected_assets['files_verified'] = True  # Expected receipt; not an IO check.
    if (row['case_contract_sha256'] != fingerprint(case)
        or row['task_name'] != case['task_name'] or row['layout_id'] != case['layout_id']
        or row['source_task_sha256'] != case['runtime']['task_source']['sha256']
        or row['asset_registry_sha256'] != file_sha(asset_registry_path(case))
        or row['case_assets_sha256'] != fingerprint(expected_assets)):
        raise ValueError('id24_case_calibration_source_or_assets_changed')
    for value in row['traits']:
        if value['trait'] not in TRAITS or type(value['value']) not in (str, bool):
            raise ValueError('id24_case_calibration_nonsemantic_value')
    for value in row['observations']:
        if value['trait'] not in TRAITS | {'visible', 'readable'} or type(value['value']) is not bool:
            raise ValueError('id24_case_calibration_noncapability_value')
    image_map = {r['view']: r['sha256'] for r in row['origin']['images']}
    for value in row['traits'] + row['observations']:
        if value['view'] not in VIEWS or image_map.get(value['view']) != value['image_sha256']:
            raise ValueError('id24_case_calibration_prior_image_unbound')
    return copy.deepcopy(row)


def automatic_receipt(case, snapshot):
    """Bind prior calibration to this actual reset without claiming a review."""
    row = case_calibration(case)
    if (snapshot.task_name != case['task_name'] or snapshot.layout_id != case['layout_id']
        or snapshot.provenance.get('id24_case_id') != case['case_id']
        or snapshot.provenance.get('id24_case_contract_sha256') != fingerprint(case)):
        raise ValueError('id24_automatic_calibration_snapshot_case_changed')
    return {
        'schema': 'agentbench.id24.automatic-calibration.v1',
        'mode': 'frozen_case_calibration_with_current_reset_measurements',
        'case_id': case['case_id'], 'case_contract_sha256': fingerprint(case),
        'table_sha256': file_sha(table_path(case)), 'implementation_sha256': file_sha(Path(__file__)),
        'case_calibration_sha256': fingerprint(row),
        'source_task_sha256': row['source_task_sha256'],
        'asset_registry_sha256': row['asset_registry_sha256'],
        'case_assets_sha256': row['case_assets_sha256'],
        'prior_evidence_sha256': fingerprint(row['origin']),
        'episode_id': snapshot.episode_id, 'snapshot_sha256': fullsnapshot_binding(snapshot),
        'current_images': [{k: r[k] for k in ('view', 'sha256')} for r in snapshot.public['images']],
        'excluded_questions': copy.deepcopy(row['excluded_questions']),
        'current_episode_human_review': False, 'cached_numeric_answers': False,
        'cached_plans': False, 'model_calls': 0, 'human_wait_seconds': 0,
    }


def verify_automatic_receipt(receipt, case, snapshot):
    expected = automatic_receipt(case, snapshot)
    if receipt != expected:
        raise ValueError('id24_automatic_calibration_receipt_changed')
    return expected


def apply_case_calibration(scene, case):
    row = case_calibration(case)
    receipt = automatic_receipt(case, scene.snapshot)
    for value in row['traits']:
        label, trait, new = value['label'], value['trait'], value['value']
        obj = scene.require(label)
        semantic = obj['semantic']
        generic_kind = trait == 'kind' and trait not in obj.get('verified_semantic_traits', [])
        if trait in semantic and not generic_kind and (type(semantic[trait]) is not type(new) or semantic[trait] != new):
            raise SceneFactMissing('calibration_conflicts_with_current_verified_trait', labels=[label])
        semantic[trait] = copy.deepcopy(new)
    scene.automatic_calibration = row
    scene.provenance['automatic_calibration_sha256'] = fingerprint(receipt)
    return receipt


def calibrated_visibility(scene, label, view, trait, base_visibility):
    """Prior capability needs current synchronized actor pixels; no fake review."""
    scene.require(label)
    rows = scene.automatic_calibration['observations']
    views = VIEWS if view == 'any' else (view,)
    values = []
    for camera in views:
        prior = [r for r in rows if (r['label'], r['view'], r['trait']) == (label, camera, trait)]
        if not prior:
            values.append(None if trait == 'readable' else base_visibility(label, camera, trait))
            continue
        # A prior positive may not manufacture an actor/mask in this reset.
        # A negative stays a calibrated limitation, not a semantic answer.
        current = base_visibility(label, camera, 'visible')
        values.append(None if current is None else prior[0]['value'] and current)
    return True if True in values else False if values and all(v is False for v in values) else None
