"""Source-bound initialization checks; never reads expert actions or plans."""
from pathlib import Path
import json


DATASET = Path('./data/evaluation24')
OOD_SCHEMA = 'pyrualean.evaluation24_ood_input.v1'


def validate_ood_spec(path):
    """OOD admission (2026-11-08, user: evaluate the OOD cases after the ID cases).  The OOD spec must match its EVALUATION_INDEX
    member (task, case_id, family, source episode, instruction, source HDF5) and carry an OOD factor that an input the harness
    consumes actually reproduces; its sources, hashes and runtime are then checked by the SAME ID validation on a validation-only
    projection (schema / family relabelled in a temporary file, never used as the effective case or shown to the policy)."""
    import copy, tempfile
    from pyrualean_full import dataset_inputs as original
    case = original.read(path)
    if case.get('schema') != OOD_SCHEMA or case.get('family') not in ('V', 'S', 'B'):
        raise ValueError('Explicit frozen dataset OOD input required')
    factor = case.get('ood_factor') or {}
    if factor.get('reproduced') is not True:
        raise ValueError('OOD factor not reproduced by any input the harness consumes: ' + str(factor.get('mechanism')))
    index = json.loads((Path(DATASET) / 'EVALUATION_INDEX.json').read_text())
    members = [m for m in index['members'] if m['task'] == case['task'] and m['case_id'] == case['case_id'] and m['family'] == case['family']]
    if len(members) != 1:
        raise ValueError('OOD case is not a unique EVALUATION_INDEX member')
    member = members[0]
    if (member['source_episode_id'], member['instruction'], member['source_hdf5']) != (case['source_episode_id'], case['instruction'], case['evaluation_source_hdf5']):
        raise ValueError('OOD case differs from its EVALUATION_INDEX member')
    projection = copy.deepcopy(case); projection.update(schema='pyrualean.evaluation24_id_input.v1', family='ID')
    with tempfile.TemporaryDirectory(prefix='ood-admission-') as d:
        q = Path(d) / 'validation_projection.json'; q.write_text(json.dumps(projection))
        checked = validate_spec(q)
    checked = dict(checked, schema=case['schema'], family=case['family'], case_id=case['case_id'], ood_family=case.get('ood_family'),
                   ood_factor=factor, evaluation_source_hdf5=case['evaluation_source_hdf5'])
    if checked['case_key'] != case['case_key']:
        raise ValueError('OOD projection changed the case key')
    return checked


def validate_spec(path):
    from pyrualean_full import dataset_inputs as original
    case=original.read(path)
    if case.get('schema')==OOD_SCHEMA:
        return validate_ood_spec(path)
    if case.get('route')!='pack_small_native':
        return original.validate_spec(path)
    # The historical adapter qualified only ABCD. Published ID cases also have
    # other source-certified orders; bind their actual order instead of changing it.
    if case.get('schema')!='pyrualean.evaluation24_id_input.v1' or case.get('family')!='ID':
        raise ValueError('Explicit frozen dataset ID input required')
    for ref in case['refs']:
        if original.digest(ref['path'])!=ref['sha256']:
            raise ValueError('Changed frozen input: '+ref['path'])
    original.require_adapter_namespace(Path(case['pipeline_root'])/'src')
    import sys
    sys.path.insert(0,str(Path(case['pipeline_root'])/'src'))
    runtime=original.read(case['runtime_resolved_path'])
    manifest=original.read(Path(case['scene_directory'])/'episode_manifest.json')
    validation=manifest['validation'];program=runtime['task_env']['program']
    if case['task']!='pack_mixed_objects_into_box_v1' or sorted(program)!=list('ABCD'):
        raise ValueError('Unqualified Pack task or source order')
    if not (validation['task_semantics_passed'] and validation['action_qualified']):
        raise ValueError('Pack dataset semantic/action input is not qualified')
    if validation['order_semantics']['expected_order']!=list(program):
        raise ValueError('Pack runtime order differs from its accepted source contract')
    if not validation['order_semantics']['passed']:
        raise ValueError('Pack source order has no accepted qualification')
    if case.get('evidence_scope')!='diagnostic_functional_variant_official_time_unqualified':
        raise ValueError('Pack SMALL requires its explicit official-time limitation')
    return case


def stage_auxiliary_demonstration(bench,out,case,change):
    """Bind the environment's existing demonstration, never the agent's actions."""
    if case['task']!='imitate_sorting_sequence':return
    from pyrualean_full import dataset_inputs as original
    aux=case['auxiliary_demonstration'];source=Path(aux['path'])
    if original.digest(source)!=aux['sha256']:
        raise ValueError('Source auxiliary demonstration changed')
    if int(aux['eval_seed_directory'])!=0:
        raise ValueError('Unqualified auxiliary demonstration directory')
    path=Path(bench)/'task/RoboDojo/tasks/imitate_sorting_sequence.py'
    before=path.read_text();needle='            data = load_pkl(traj_path)'
    if before.count(needle)!=1:raise ValueError('Native auxiliary loader changed')
    # Published ID seeds are remapped from their certified evaluation layout ID.
    # Only the native environment reads this file; no trajectory is given to VLM.
    replacement='            traj_path = '+repr(str(source))+'\n'+needle
    change(path,before.replace(needle,replacement))
    (Path(out)/'source_auxiliary_demonstration_binding.json').write_text(json.dumps(dict(
        task=case['task'],seed=case['seed'],source_episode_id=case['source_episode_id'],
        source_path=str(source),source_sha256=aux['sha256'],eval_layout_id=aux['eval_layout_id'],
        control_count=aux['control_count'],native_environment_only=True,
        agent_future_actions_supplied=False,task_order_and_success_predicate_changed=False),indent=2)+'\n')
