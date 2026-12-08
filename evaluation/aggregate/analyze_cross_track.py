"""Reproduce task strengths and condition responses from frozen result records.

No model execution. Dependencies: numpy, matplotlib. Run from any directory:
  python scripts/analyze_cross_track.py --preview-dir /external/review/directory
  python scripts/analyze_cross_track.py --check
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import itertools
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get('ROBOEXAM_DATA_ROOT') or os.environ.get('ROBOEXAM_PAPER_ROOT') or Path(__file__).resolve().parents[1])
DATA = ROOT / 'data/cross_track_20261115'
T1 = ['gpt-6.1-sol-xhigh', 'deepseek-v4.1-flash-high',
      'minimax-m3.1-flash-high', 'glm-5.3-flash-high', 'gpt-6-luna-xhigh']
T3 = ['G05', 'HyVLA', 'XVLA', 'Pi_05', 'OpenDM', 'OpenWAM', 'FastWAM']
T2 = ['motus', 'ctrl_world', 'lingbot_va', 'pelican_sim', 'irasim']
CONDITIONS = ['ID', 'V', 'S', 'B', 'REC']
METRICS = ['position_mm', 'mmse']
SEED = 20261113
RESAMPLES = 10000


def interval(values, scale=1):
    values = np.asarray(values, float)
    indices = np.random.default_rng(SEED).integers(
        len(values), size=(RESAMPLES, len(values)))
    samples = values[indices].mean(axis=1) * scale
    return dict(n_tasks=len(values), mean=float(values.mean() * scale),
                ci95=np.quantile(samples, [.025, .975]).tolist())


def compute():
    manifest = json.loads((DATA / 'source_manifest.json').read_text())
    for source in manifest['sources']:
        assert hashlib.sha256((ROOT / source['path']).read_bytes()).hexdigest() == source['sha256'], source['path']
    episodes = json.loads((ROOT / 'data/track_results_20261112/episodes.json').read_text())
    episodes += json.loads((ROOT / 'data/policy_results_20261115/episodes.json').read_text())
    records = defaultdict(list)
    for row in episodes:
        if row['model'] in T1 + T3 and row['success'] is not None:
            records[row['model'], row['task'], row['setting']].append(row['success'])
    cells = {k: float(np.mean(v)) for k, v in records.items()}
    common = sorted(set.intersection(*[
        {(t, c) for m, t, c in cells if m == model} for model in T1 + T3]))
    tasks = sorted({t for t, c in common})
    complete = [t for t in tasks if all((t, c) in common for c in CONDITIONS)]
    assert len(common) == 113 and len(tasks) == 24 and len(complete) == 17
    assert Counter(c for t, c in common) == dict(ID=24, V=24, S=24, B=19, REC=22)
    with (ROOT / 'data/acwm_results_20261112/cases.csv').open() as f:
        videos = list(csv.DictReader(f))
    video_groups = defaultdict(list)
    for row in videos:
        video_groups[row['model'], row['task'].lower(), row['family']].append(row)
    errors = {k: {metric: float(np.mean([float(r[metric]) for r in rows]))
                  for metric in METRICS} for k, rows in video_groups.items()}
    assert len(videos) == 3000 and len(errors) == 600
    assert all(len(rows) == 5 for rows in video_groups.values())
    families = {'T1': T1, 'T3': T3}
    family_cells = {g: {(t, c): float(np.mean([cells[m, t, c] for m in models]))
                        for t, c in common} for g, models in families.items()}
    profiles = {t: {g: float(np.mean([family_cells[g][t, c] for c in CONDITIONS
                                     if (t, c) in common])) for g in families}
                for t in tasks}
    for t in tasks:
        for m in [T1[0], T3[0]]:
            profiles[t][m] = float(np.mean([cells[m, t, c] for c in CONDITIONS
                                           if (t, c) in common]))
    shifts, model_shifts, complete_shifts = {}, {}, {}
    for condition in CONDITIONS[1:]:
        eligible = [t for t in tasks if (t, condition) in common]
        shifts[condition], complete_shifts[condition] = {}, {}
        for g, models in families.items():
            delta = lambda t: np.mean([cells[m, t, condition] - cells[m, t, 'ID'] for m in models])
            shifts[condition][g] = interval([delta(t) for t in eligible], 100)
            complete_shifts[condition][g] = interval([delta(t) for t in complete], 100)
            for model in models:
                model_shifts.setdefault(model, {})[condition] = interval(
                    [cells[model, t, condition] - cells[model, t, 'ID'] for t in eligible], 100)
        for metric in METRICS:
            log_ratio = lambda m, t: np.log2(errors[m, t, condition][metric] / errors[m, t, 'ID'][metric])
            result = interval([np.mean([log_ratio(m, t) for m in T2]) for t in eligible])
            result.update(ratio=2 ** result['mean'], ratio_ci95=[2 ** x for x in result['ci95']])
            shifts[condition]['T2_' + metric] = result
            complete_shifts[condition]['T2_' + metric] = interval(
                [np.mean([log_ratio(m, t) for m in T2]) for t in complete])
            for model in T2:
                result = interval([log_ratio(model, t) for t in eligible])
                result.update(ratio=2 ** result['mean'], ratio_ci95=[2 ** x for x in result['ci95']])
                model_shifts.setdefault(model, {})[condition + '_' + metric] = result
    sensitivity = {}
    for g, models in families.items():
        nonzero = [t for t in tasks if family_cells[g][t, 'ID'] > 0]
        sensitivity[g] = dict(nonzero_ID_tasks=nonzero, visual_shift=interval(
            [family_cells[g][t, 'V'] - family_cells[g][t, 'ID'] for t in nonzero], 100))
    gaps = {}
    for t in tasks:
        values = []
        for g, models in families.items():
            for omit in models:
                alternative = np.mean([cells[m, t, c] for m in models if m != omit
                                       for c in CONDITIONS if (t, c) in common])
                values.append(100 * (alternative - profiles[t]['T3'] if g == 'T1'
                                      else profiles[t]['T1'] - alternative))
        gaps[t] = dict(gap_pp=100 * (profiles[t]['T1'] - profiles[t]['T3']),
                       leave_one_model_out_range_pp=[min(values), max(values)])
    contrast = interval([
        (family_cells['T3'][t, 'V'] - family_cells['T3'][t, 'ID']) -
        (family_cells['T1'][t, 'V'] - family_cells['T1'][t, 'ID']) for t in tasks], 100)
    summary = dict(scope=dict(common_cells=common, complete_tasks=complete,
                             tasks=tasks, T1=T1, T3=T3, T2=T2),
                   profiles=profiles, task_gaps=gaps, shifts=shifts,
                   model_shifts=model_shifts, complete_panel_shifts=complete_shifts,
                   visual_response_T3_minus_T1_pp=contrast, floor_sensitivity=sensitivity,
                   shared_zero_tasks=[t for t in tasks if profiles[t]['T1'] == profiles[t]['T3'] == 0],
                   bootstrap=dict(unit='task', resamples=RESAMPLES, seed=SEED,
                                  scope='fixed evaluated model rosters; descriptive percentile intervals'))
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator='\n')
    writer.writerow(['task', 'condition', *T1, *T3,
                     *[m + '_' + metric for m in T2 for metric in METRICS]])
    for task, condition in common:
        writer.writerow([task, condition, *[cells[m, task, condition] for m in T1 + T3],
                         *[errors[m, task, condition][metric] for m in T2 for metric in METRICS]])
    return summary, buffer.getvalue()


def additional_checks(summary, cells_csv):
    """Paired condition contrasts and all five-of-seven policy subsets."""
    rows = list(csv.DictReader(io.StringIO(cells_csv)))
    lookup = {(r['task'], r['condition']): r for r in rows}
    contrasts, subsets = {}, {}
    for condition in CONDITIONS[1:]:
        tasks = [t for t in summary['scope']['tasks'] if (t, condition) in lookup]
        def delta(models, task):
            return np.mean([float(lookup[task, condition][m]) -
                            float(lookup[task, 'ID'][m]) for m in models])
        contrasts[condition] = interval([delta(T3, t) - delta(T1, t) for t in tasks], 100)
    for task in summary['scope']['tasks']:
        gaps = []
        for models in itertools.combinations(T3, 5):
            policy_mean = np.mean([float(r[m]) for r in rows if r['task'] == task for m in models])
            gaps.append(100 * (summary['profiles'][task]['T1'] - policy_mean))
        subsets[task] = dict(gap_min=min(gaps), gap_max=max(gaps), count=len(gaps))
    return dict(condition_T3_minus_T1_pp=contrasts, five_of_seven_policy_subsets=subsets)


NAMES = {
    'arrange_largest_number': 'Arrange largest number', 'build_tower': 'Build tower',
    'classify_objects_by_language': 'Classify by language',
    'clear_keyboard_then_close_laptop': 'Clear keyboard, close laptop',
    'cover_blocks': 'Cover blocks', 'find_category_outlier': 'Category outlier',
    'fold_clothes': 'Fold clothes', 'hang_mugs': 'Hang mugs',
    'hold_button_until_cue': 'Hold button until cue', 'hold_water_mug': 'Hold water mug',
    'imitate_sorting_sequence': 'Imitate sorting sequence', 'insert_key': 'Insert key',
    'match_and_pick_from_conveyor': 'Match / pick from conveyor',
    'mirror_pair_layout': 'Mirror pair layout', 'pack_mixed_objects_into_box_v1': 'Pack mixed objects',
    'place_between_references': 'Place between references', 'play_stacking_toy': 'Play stacking toy',
    'pour_liquid_into_cup': 'Pour liquid', 'press_by_number': 'Press by number', 'push_t': 'Push T',
    'set_button_colors': 'Set button colors', 'solve_equation': 'Solve equation',
    'stack_bowls': 'Stack bowls', 'store_tools_in_toolbox': 'Store tools in toolbox'}
MODEL_NAMES = ['GPT-6.1 Sol', 'DeepSeek V4.1', 'MiniMax M3.1', 'GLM-5.3', 'GPT-6 Luna',
               'G0.5', 'HyVLA', 'X-VLA', r'$\pi_{0.5}$', 'OpenDM', 'OpenWAM', 'Fast-WAM']


def figures(summary, preview_dir=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.titlesize': 9,
                         'axes.labelsize': 8, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
                         'svg.hashsalt': 'roboexam-cross-track-20261113'})
    blue, orange, purple, gray = '#2463A6', '#C07624', '#7257A8', '#77828E'
    profile, shifts = summary['profiles'], summary['shifts']
    tasks = sorted(profile)

    def save(fig, name):
        for extension in ['pdf', 'svg']:
            metadata = {'CreationDate': None, 'ModDate': None} if extension == 'pdf' else {'Date': None}
            destination = ROOT / 'figures' / (name + '.' + extension)
            fig.savefig(destination, metadata=metadata)
            if extension == 'svg':
                destination.write_text('\n'.join(line.rstrip() for line in destination.read_text().splitlines()) + '\n')
        if preview_dir:
            preview_dir.mkdir(parents=True, exist_ok=True)
            fig.savefig(preview_dir / (name + '.png'), dpi=220)
        plt.close(fig)

    def grid(ax, axis='x'):
        ax.grid(axis=axis, color='#E0E5EB', lw=.5)
        ax.set_axisbelow(True)
        for side in ['left', 'bottom']:
            ax.spines[side].set_color('#A4AFBA')

    # One compact, double-column figure for both main-text questions.
    fig = plt.figure(figsize=(7, 3.15))
    ax = fig.add_axes([.205, .18, .255, .69])
    selected = ['find_category_outlier', 'set_button_colors',
                'clear_keyboard_then_close_laptop', 'place_between_references',
                'pack_mixed_objects_into_box_v1', 'stack_bowls', 'pour_liquid_into_cup']
    values = [summary['task_gaps'][t]['gap_pp'] for t in selected]
    ax.barh(range(7), values, height=.48, color=[blue if v > 0 else orange for v in values])
    labels = [NAMES[t] for t in selected]
    labels[2] = 'Clear keyboard,\nclose laptop'
    labels[3] = 'Place between\nreferences'
    ax.set_yticks(range(7), labels)
    ax.invert_yaxis()
    ax.axvline(0, color=gray, lw=.6)
    ax.set_xlim(-47, 49)
    ax.set_xticks([-40, -20, 0, 20, 40])
    ax.set_xlabel('T1 minus T3 TSR (pp)')
    ax.tick_params(axis='y', length=0, pad=4)
    for i, value in enumerate(values):
        ax.text(value + (1.4 if value > 0 else -1.4), i, f'{value:+.1f}',
                va='center', ha='left' if value > 0 else 'right', fontsize=7)
    grid(ax)
    fig.text(.025, .95, '(a) Task-specific strengths', fontsize=9, weight='bold')

    ax = fig.add_axes([.59, .59, .39, .28])
    x = np.arange(4)
    for family, offset, color in [('T1', -.035, blue), ('T3', .035, orange)]:
        vals = np.array([shifts[c][family]['mean'] for c in CONDITIONS[1:]])
        ci = np.array([shifts[c][family]['ci95'] for c in CONDITIONS[1:]])
        ax.errorbar(x + offset, vals, yerr=[vals-ci[:, 0], ci[:, 1]-vals],
                    fmt='o-', ms=3.5, lw=1, capsize=2, color=color, label=family)
    ax.axhline(0, color=gray, lw=.6, ls='--')
    ax.set_xticks(x, ['V-OOD', 'S-OOD', 'B-OOD', 'REC'])
    ax.set_xlim(-.25, 3.25)
    ax.set_ylim(-16, 10)
    ax.set_yticks([-10, 0, 10])
    ax.set_ylabel('TSR change (pp)', fontsize=7.5)
    ax.legend(frameon=False, ncol=2, fontsize=7, loc='upper right',
              bbox_to_anchor=(1, 1.42), handlelength=1.4, columnspacing=1)
    grid(ax, 'y')
    fig.text(.52, .95, '(b) Execution change from ID', fontsize=9, weight='bold')

    ax = fig.add_axes([.59, .16, .39, .28])
    for metric, offset, color, name in [('position_mm', -.035, purple, 'EE position'),
                                       ('mmse', .035, gray, 'M-MSE')]:
        vals = np.array([shifts[c]['T2_'+metric]['ratio'] for c in CONDITIONS[1:]])
        ci = np.array([shifts[c]['T2_'+metric]['ratio_ci95'] for c in CONDITIONS[1:]])
        ax.errorbar(x + offset, vals, yerr=[vals-ci[:, 0], ci[:, 1]-vals],
                    fmt='s-' if metric == 'mmse' else 'o-', ms=3.2, lw=1,
                    capsize=2, color=color, label=name)
    ax.axhline(1, color=gray, lw=.6, ls='--')
    ax.set_xticks(x, ['V-OOD', 'S-OOD', 'B-OOD', 'REC'])
    ax.set_xlim(-.25, 3.25)
    ax.set_ylim(.65, 3.7)
    ax.set_yticks([1, 2, 3])
    ax.set_ylabel('Error / ID error', fontsize=7.5)
    ax.legend(frameon=False, fontsize=6.8, loc='upper right', handlelength=1.3)
    grid(ax, 'y')
    fig.text(.52, .49, '(c) T2 prediction error relative to ID', fontsize=9, weight='bold')
    # The combined layout is archived; current main-text panels are rendered
    # by render_compact_results.py. Do not overwrite the historical asset.
    plt.close(fig)

    # Full task profiles with overlapping design tags, placed in the supplement.
    tag_map = {}
    for line in (ROOT / 'tables/task_capability_mapping.tex').read_text().splitlines():
        columns = line.split('&')
        if len(columns) == 8 and any('checkmark' in c for c in columns[1:7]):
            name = columns[0].strip().lower().replace(' ', '_')
            tag_map[name] = [int('checkmark' in c) for c in columns[1:7]]
    assert len(tag_map) == 24
    order = sorted(tasks, key=lambda t: profile[t]['T1'] - profile[t]['T3'], reverse=True)
    fig = plt.figure(figsize=(7, 5.4))
    gs = fig.add_gridspec(1, 3, left=.28, right=.98, top=.91, bottom=.09,
                          width_ratios=[1.05, 1.5, .9], wspace=.24)
    ax = fig.add_subplot(gs[0])
    matrix = np.array([[100*profile[t][g] for g in ['T1', 'T3']] for t in order])
    ax.imshow(matrix, cmap='Blues', vmin=0, vmax=100, aspect='auto')
    ax.set_xticks([0, 1], ['T1', 'T3'])
    ax.xaxis.tick_top()
    ax.set_yticks(range(24), [NAMES[t] for t in order], fontsize=7)
    ax.tick_params(length=0, pad=4)
    for i in range(24):
        for j in range(2):
            ax.text(j, i, f'{matrix[i,j]:.1f}', ha='center', va='center', fontsize=6.7,
                    color='white' if matrix[i,j] > 58 else '#253645')
    ax.set_title('TSR (%)', pad=23)
    ax2 = fig.add_subplot(gs[1], sharey=ax)
    for i, t in enumerate(order):
        v = summary['task_gaps'][t]
        color = blue if v['gap_pp'] > 0 else orange if v['gap_pp'] < 0 else gray
        ax2.plot([0, v['gap_pp']], [i, i], color=color, alpha=.25, lw=3)
        ax2.plot(v['leave_one_model_out_range_pp'], [i, i], color=color, lw=1)
        ax2.scatter(v['gap_pp'], i, color=color, s=12, zorder=3)
    ax2.tick_params(axis='y', left=False, labelleft=False)
    ax2.axvline(0, color=gray, lw=.5)
    ax2.set_xlim(-45, 43)
    ax2.set_xticks([-40, -20, 0, 20, 40])
    ax2.set_xlabel('T1 minus T3 (pp)')
    ax2.set_title('Task advantage', pad=23)
    grid(ax2)
    ax3 = fig.add_subplot(gs[2], sharey=ax)
    for i, t in enumerate(order):
        for j, member in enumerate(tag_map[t]):
            ax3.scatter(j, i, s=14, marker='s', color='#238074' if member else '#E5EAF0')
    ax3.set_xlim(-.5, 5.5)
    ax3.set_xticks(range(6), list('GRFPSM'))
    ax3.xaxis.tick_top()
    ax3.tick_params(axis='y', left=False, labelleft=False)
    ax3.tick_params(axis='x', length=0)
    ax3.set_title('Design tags', pad=23)
    for target in [ax, ax3]:
        for spine in target.spines.values(): spine.set_visible(False)
    save(fig, 'cross_track_task_profiles')

    fig = plt.figure(figsize=(7, 3.6))
    gs = fig.add_gridspec(1, 2, left=.16, right=.985, top=.88, bottom=.14,
                          width_ratios=[1.1, 1], wspace=.47)
    ax = fig.add_subplot(gs[0])
    values = np.array([[summary['model_shifts'][m][c]['mean'] for c in CONDITIONS[1:]] for m in T1+T3])
    extent = max(13, float(np.ceil(np.abs(values).max())))
    ax.imshow(values, cmap='RdBu', norm=TwoSlopeNorm(vmin=-extent, vcenter=0, vmax=extent), aspect='auto')
    ax.set_yticks(range(len(T1 + T3)), MODEL_NAMES, fontsize=7)
    ax.set_xticks(range(4), ['V', 'S', 'B', 'REC'])
    ax.tick_params(length=0)
    ax.set_title('(a) TSR change from ID (pp)', fontsize=8.5)
    ax.axhline(4.5, color='white', lw=2)
    for i in range(len(T1 + T3)):
        for j in range(4):
            value = values[i,j] if abs(values[i,j]) >= .05 else 0
            ax.text(j, i, f'{value:+.1f}', ha='center', va='center', fontsize=6.8,
                    color='white' if abs(value) > extent * .65 else '#253645')
    ax = fig.add_subplot(gs[1])
    values = np.array([[summary['model_shifts'][m][c+'_position_mm']['ratio'] for c in CONDITIONS[1:]] for m in T2])
    ax.imshow(np.log2(values), cmap='RdBu_r', norm=TwoSlopeNorm(vmin=-1.8, vcenter=0, vmax=1.8), aspect='auto')
    ax.set_yticks(range(5), ['Motus', 'Ctrl-World', 'LingBot-VA', 'Pelican-Sim', 'IRASim'], fontsize=7)
    ax.set_xticks(range(4), ['V', 'S', 'B', 'REC'])
    ax.tick_params(length=0)
    ax.set_title('(b) T2 EE error / ID error', fontsize=8.5)
    for i in range(5):
        for j in range(4):
            ax.text(j, i, f'{values[i,j]:.2f}', ha='center', va='center', fontsize=7,
                    color='white' if np.log2(values[i,j]) > 1.1 else '#253645')
    save(fig, 'cross_track_model_responses')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--preview-dir', type=Path)
    args = parser.parse_args()
    summary, cells_csv = compute()
    serialized = json.dumps(summary, indent=2, allow_nan=False) + '\n'
    extra = json.dumps(additional_checks(summary, cells_csv), indent=2, allow_nan=False) + '\n'
    if args.check:
        assert (DATA / 'summary.json').read_text() == serialized
        assert (DATA / 'task_condition_scores.csv').read_text() == cells_csv
        assert (DATA / 'additional_checks.json').read_text() == extra
        print('PASS: frozen source hashes, 113 shared cells, 24 task profiles, and condition statistics reproduced.')
    else:
        (DATA / 'summary.json').write_text(serialized)
        (DATA / 'task_condition_scores.csv').write_text(cells_csv)
        (DATA / 'additional_checks.json').write_text(extra)
        figures(summary, args.preview_dir)
        print('Wrote seven-policy cross-track statistics and two supplementary vector figures.')


if __name__ == '__main__':
    main()
