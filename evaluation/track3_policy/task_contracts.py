"""Resolve task goals from the actual episode, never from its ID number."""
import re

from .episode_binding import resolve_rule_profile


TASKS = frozenset(('arrange_largest_number', 'build_tower', 'hang_mugs',
                  'imitate_sorting_sequence', 'insert_key', 'match_and_pick_from_conveyor',
                  'pour_liquid_into_cup', 'press_by_number', 'push_T', 'solve_equation',
                  'stack_bowls', 'classify_objects_by_language', 'cover_blocks', 'fold_clothes',
                  'pack_mixed_objects_into_box_v1', 'play_stacking_toy', 'set_button_colors',
                  'store_tools_in_toolbox', 'clear_keyboard_then_close_laptop',
                  'find_category_outlier', 'hold_button_until_cue', 'hold_water_mug',
                  'mirror_pair_layout', 'place_between_references'))


def layout_records(layout):
    records = {}
    for kind in ('Rigid', 'Articulation', 'Garment', 'Geometry', 'Fluid'):
        for group in layout.get(kind, {}).values():
            for record in group:
                if record.get('label'):
                    records[record['label']] = record
    return records


def episode_contract(task, layout, manifest=None, initial=None, context=None, rule_profile=None):
    """Return semantic stages; adapters bind them to physical predicates.

    Covering stages name block colors, while their target sets are cups. The
    cup for an uncover stage is resolved from actual coverage at that time.
    `context` contains runtime-derived targets (equation solutions, conveyor
    target, and reference-trajectory order), not guesses from a static table.
    """
    if task not in TASKS:
        raise ValueError(f'unsupported task: {task}')
    manifest, initial, context = manifest or {}, initial or {}, context or {}
    profile = resolve_rule_profile(rule_profile)
    records = layout_records(layout)
    labels = set(records)
    instruction = manifest.get('instruction', '')
    stages, scores, strict = [], [], False

    def prefix(pattern):
        return sorted(x for x in labels if re.fullmatch(pattern, x))

    def stage(name, targets, **extra):
        return dict(name=name, targets=sorted(targets), **extra)

    if task == 'arrange_largest_number':
        feasible = prefix(r'digit_\d+')
    elif task == 'build_tower':
        feasible = prefix(r'block\d+')
    elif task == 'hang_mugs':
        feasible = prefix(r'mug\d+')
    elif task == 'imitate_sorting_sequence':
        feasible = prefix(r't\d+')
        order = context.get('reference_order')
        if not order or len(set(order)) != len(order) or set(order) != set(feasible):
            raise ValueError('imitate requires the loaded auxiliary trajectory target_label order')
        stages = [stage('place_in_basket', [label]) for label in order]
        scores, strict = [5, 15, 30, 50, 100], True
    elif task == 'match_and_pick_from_conveyor':
        feasible = context.get('conveyor_targets', [])
        if not feasible:
            raise ValueError('conveyor requires the actual task target binding')
    elif task == 'solve_equation':
        groups = context.get('equation_groups')
        if groups:
            feasible = sorted({label for item in groups for label in item['missing_list']})
            stages = [stage('complete_equation', item['missing_list'],
                            question_id=item['question_id'], missing_mat=item['missing_mat'])
                      for item in groups]
            scores = [100.0 * (i + 1) / len(groups) for i in range(len(groups))]
        else:
            feasible = context.get('equation_solutions', [])
        if not feasible:
            raise ValueError('equation requires labels of valid missing symbols/numbers')
    elif task == 'press_by_number':
        feasible = ['button0', 'button1', 'button2']
        stages = [stage('first_red_and_blue', ['button0', 'button2']),
                  stage('second_red_and_blue', ['button1', 'button2'])]
        scores, strict = [30, 100], True
    elif task == 'clear_keyboard_then_close_laptop':
        obstacles = sorted(initial.get('obstacles', []))
        if not obstacles or not set(obstacles) <= labels or 'laptop' not in labels:
            raise ValueError('clear_keyboard requires measured obstacle labels and laptop')
        feasible = obstacles + ['laptop']
        stages = [stage('objects_released_stable_on_mat', obstacles, duration_s=0.5,
                        score_conditions=['fully_on_mat', 'released', 'supported_by_mat']),
                  stage('lid_closed_released_stable', ['laptop'], duration_s=0.5,
                        score_conditions=['lid_angle_deg<=10', 'lid_released', 'obstacles_remain_on_mat'])]
        scores, strict = [30, 100], True
    elif task == 'find_category_outlier':
        target = initial.get('target')
        if target not in labels or target not in initial.get('objects', {}):
            raise ValueError('outlier target must come from this episode initial state')
        feasible = [target]
        lift_gate = 'center_height_gain_m>=0.08' if profile == 'strict' else 'center_height_gain_m>=0.03'
        conds = ['held_by_arm', lift_gate, 'off_table']
        if profile == 'strict':
            conds.append('stable_0.5s')
        stages = [stage('outlier_lifted_and_held', feasible, duration_s=0.5, score_conditions=conds)]
        scores = [100]
    elif task == 'hold_button_until_cue':
        feasible = ['mallet', 'button']
        stages = [stage('head_hold_until_cue', feasible,
                        score_conditions=['head_only_contact', 'center_error_m<=0.015', 'continuous_press_until_cue']),
                  stage('release_after_cue', feasible, duration_s=0.5,
                        score_conditions=[f"fully_released_within_{initial['release_window']:g}s", 'no_contact', 'no_repress'])]
        scores, strict = [30, 100], True
    elif task == 'hold_water_mug':
        feasible = ['cup']
        if 'fluid' not in initial or 'water' not in labels:
            raise ValueError('hold_water_mug requires the episode fluid contract and water layout')
        mug_conds = (
            ['height_gain_m_in_[0.08,0.12]', 'off_table', 'tilt_deg<=8', 'effective_water_retained>=0.95']
            if profile == 'strict'
            else ['height_gain_m_in_[0.05,0.12]', 'off_table', 'tilt_deg<=20', 'effective_water_retained>=0.80']
        )
        stages = [stage('upright_hold_with_water', feasible, duration_s=1.0, score_conditions=mug_conds)]
        scores = [100]
    elif task == 'mirror_pair_layout':
        feasible = sorted(initial.get('targets', {}))
        pairs = initial.get('mirror_pairs')
        if pairs is None:
            pairs = {label: label.replace('loose_', 'reference_', 1) for label in feasible}
        references = initial.get('objects', {})
        if (not feasible or set(feasible) != set(pairs)
                or any(not label.startswith(('loose_block', 'loose_short')) for label in feasible)
                or any(ref not in references or references[ref].get('role') != 'reference'
                       for ref in pairs.values())):
            raise ValueError('mirror targets and reference pairs must match this episode')
        mirror_conds = ['all_position_error_m<=0.015', 'each_short_axis_error_deg<=15', 'all_released_stable']
        if profile == 't3':
            mirror_conds.append('both_robot_arms_back_to_origin')
        stages = [stage('first_mirror_placement', feasible, duration_s=0.5,
                        score_conditions=['either_target_released_stable']),
                  stage('all_mirror_placements', feasible, duration_s=0.5,
                        score_conditions=mirror_conds)]
        scores = [30, 100]
    elif task == 'place_between_references':
        feasible = ['figurine']
        if 'midpoint' not in initial:
            raise ValueError('place_between_references requires the initial reference midpoint')
        place_conds = ['midpoint_xy_error_m<=0.05', 'clearance_from_each_reference_m>=0.02',
                       'supported_by_table', 'not_inside_bowl']
        if profile == 't3':
            place_conds.append('both_robot_arms_back_to_origin')
        stages = [stage('figurine_released_stable_between_references', feasible,
                        duration_s=0.5, score_conditions=place_conds)]
        scores = [100]
    elif task == 'classify_objects_by_language':
        feasible = prefix(r'cat\d+_\d+')
        groups = sorted({label.split('_')[0] for label in feasible})
        routing = manifest.get('label_routing', {group: 'basket' + group[3:] for group in groups})
        if set(routing) != set(groups):
            raise ValueError('category-to-basket mapping does not match scene')
        stages = [stage(group, [x for x in feasible if x.startswith(group + '_')],
                        destination=routing[group]) for group in groups]
        scores = [10, 40, 100]
    elif task == 'cover_blocks':
        feasible = prefix(r'cup\d+')
        spatial = sorted(('red', 'green', 'blue'), key=lambda x: records[x]['default_pos'][0])
        prompt_order = re.findall(r'\b(red|green|blue)\b', instruction, re.I)
        order = layout.get('task_program', {}).get('uncover_order', prompt_order)
        if (len(prompt_order) != 3 or prompt_order != order
                or len(order) != 3 or set(order) != set(spatial)):
            raise ValueError('cover_blocks requires an unambiguous uncover order in the episode instruction')
        stages = [stage('cover', feasible, block=color, selector='unused_cups') for color in spatial]
        stages += [stage('uncover', feasible, block=color, selector='cup_covering_block') for color in order]
        scores, strict = [0, 0, 5, 15, 30, 100], True
    elif task == 'fold_clothes':
        feasible = ['target']
        order = re.findall(r'\b(left sleeve|right sleeve|lower part)\b', instruction)
        if len(order) != 3 or set(order) != {'left sleeve', 'right sleeve', 'lower part'}:
            raise ValueError('fold_clothes requires all three fold regions in the prompt')
        stages = [stage(part, feasible) for part in order]
        scores, strict = [20, 50, 100], True
    elif task == 'pack_mixed_objects_into_box_v1':
        feasible = list('ABCD')
        order = manifest.get('task_order')
        prompt_order = re.findall(r'\(([A-D])\)', instruction)
        if not order or sorted(order) != feasible or prompt_order != order:
            raise ValueError('pack order is missing or disagrees with prompt')
        stages = [stage('release_stable_in_box', [label], destination='box') for label in order]
        scores, strict = [25, 50, 75, 100], True
    elif task == 'play_stacking_toy':
        feasible = prefix(r'block\d+')
        shapes = {'pentagonal': 0, 'five-pointed star': 0,
                  'square': 1, 'rectangular': 2, 'rectangle': 2,
                  'circular': 3, 'circle': 3}
        order = re.findall(r'\b(\d+)\s+(five-pointed star|pentagonal|square|rectangular|rectangle|circular|circle)\b', instruction, re.I)
        if len(order) != 4 or len({shapes[shape.lower()] for _, shape in order}) != 4:
            raise ValueError('stacking toy requires four shape groups in the prompt')
        for count, shape in order:
            group = [x for x in feasible if records[x]['category_idx'] == shapes[shape.lower()]]
            if len(group) != int(count):
                raise ValueError('stacking toy prompt count differs from scene group')
            stages.append(stage(shape, group))
        scores, strict = [10, 30, 60, 100], True
    elif task == 'store_tools_in_toolbox':
        feasible = ['hammer', 'pliers', 'tape_measure', 'wrench']
        order = manifest.get('task_order') or manifest.get('tool_order')
        prompt_order = [x.replace(' ', '_') for x in re.findall(r'\b(hammer|pliers|tape measure|wrench)\b', instruction)]
        # Generic matching-slot recovery prompts follow the source free-order protocol.
        free_recovery = (bool(__import__("os").environ.get("FAILURE_HDF"))
                         and not prompt_order and "matching" in instruction.lower())
        if free_recovery:
            order = feasible
        elif not order or sorted(order) != feasible or order != prompt_order:
            raise ValueError("tool order missing or inconsistent with prompt")
        stages = [stage("release_in_slot", [label], destination=label + "_slot") for label in order]
        scores, strict = [25, 50, 75, 100], not free_recovery
    elif task == 'set_button_colors':
        feasible = ['left_button', 'right_button']
        colors = ['red', 'blue', 'green']
        left = re.search(r'\bleft(?: button)?\b(?:(?!\bright\b).){0,40}?\b(red|blue|green)\b', instruction, re.I)
        right = re.search(r'\bright(?: button)?\b(?:(?!\bleft\b).){0,40}?\b(red|blue|green)\b', instruction, re.I)
        if left is None or right is None:
            raise ValueError('missing button target colors in prompt')
        targets = [colors.index(left.group(1).lower()), colors.index(right.group(1).lower())]
        if initial.get('target_colors') != targets:
            raise ValueError('button initial state disagrees with prompt')
        if len(initial.get('start_colors', [])) != 2:
            raise ValueError('missing initial button colors')
        stages = [stage('target_color', [label], target_color=color)
                  for label, color in zip(feasible, targets)]
        scores = [15, 30]
    else:
        feasible = {'insert_key': ['key'], 'pour_liquid_into_cup': ['bottle'],
                    'push_T': ['t'], 'stack_bowls': ['bowl0', 'bowl1', 'bowl2']}[task]
    if not feasible or not set(feasible) <= labels:
        raise ValueError(f'{task}: feasible targets missing from current layout: {set(feasible) - labels}')
    reward_conditions = {
        'clear_keyboard_then_close_laptop': [
            'score_01_completed_before_lid_closure_over_10_deg',
            'score_02_completed', 'all_obstacles_still_fully_on_mat',
            *(['laptop_base_translation_m<=0.02_throughout'] if profile == 'strict' else []),
        ],
        'find_category_outlier': [
            'score_01_completed', 'each_nontarget_translation_m<=0.02_at_completion'],
        'hold_button_until_cue': [
            'score_01_then_score_02', 'no_early_release', 'head_only_centered_contact',
            f"release_within_{initial.get('release_window', 1):g}s_of_cue", 'no_repress_after_release'],
        'hold_water_mug': (
            ['score_01_completed', 'tilt_deg<=8_since_height_gain_m>=0.01',
             'effective_water_retained>=0.95_since_lift', 'scattered_component_ignored_ratio<=0.20']
            if profile == 'strict'
            else ['score_01_completed', 'tilt_deg<=20_since_height_gain_m>=0.01',
                  'effective_water_retained>=0.80_since_lift', 'scattered_component_ignored_ratio<=0.20']
        ),
        'mirror_pair_layout': [
            'score_02_completed', 'references_translation_m<=0.01_throughout',
            'references_rotation_deg<=3_throughout', 'loose_objects_table_supported',
            'loose_objects_nonoverlapping',
            *(['both_robot_arms_back_to_origin'] if profile == 't3' else []),
        ],
        'place_between_references': [
            'score_01_completed', 'figurine_not_in_bowl',
            'speaker_and_bowl_translation_m<=0.02_throughout',
            *(['both_robot_arms_back_to_origin'] if profile == 't3' else []),
        ],
        **({'set_button_colors': ['all_target_colors_matched', 'all_released_untouched_0.5s']}
           if profile == 'strict' else {}),
    }.get(task)
    initial_targets = stages[0]['targets'] if strict else feasible
    return dict(task=task, rule_profile=profile, feasible_target_objects=sorted(feasible),
                initial_target_objects=sorted(initial_targets), stages=stages,
                scores=scores, final_score=100 if task == 'set_button_colors' else None,
                strict_order=strict, instruction=instruction,
                schema='task_goal_sets.v1', reward_conditions=reward_conditions,
                ordered_target_sets=[item['targets'] for item in stages] if strict else [sorted(feasible)],
                orientation_required=False if task == 'pack_mixed_objects_into_box_v1' else None)
