"""Reproduce case-eligible capability contrasts and complete task profiles.

Uses archived outcomes only. No model or simulator calls. --check does not write.
"""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get('ROBOEXAM_DATA_ROOT') or os.environ.get('ROBOEXAM_PAPER_ROOT') or Path(__file__).resolve().parents[1])
DATA = ROOT / 'data/capability_contrasts_20261127'
T1 = ['gpt-6.1-sol-xhigh', 'deepseek-v4.1-flash-high',
      'minimax-m3.1-flash-high', 'glm-5.3-flash-high', 'gpt-6-luna-xhigh']
T3 = ['G05', 'HyVLA', 'XVLA', 'Pi_05', 'OpenDM', 'OpenWAM', 'FastWAM']
CONDITIONS = ['ID', 'V', 'S', 'B', 'REC']
SEED, DRAWS = 20261116, 10000


def load():
    tags = {}
    for line in (ROOT / 'tables/task_capability_mapping.tex').read_text().splitlines():
        cells = [c.strip() for c in line.split('&')]
        if len(cells) == 8 and any('checkmark' in c for c in cells[1:7]):
            tags[cells[0].lower().replace(' ', '_')] = [
                tag for tag, c in zip('GRFPSM', cells[1:7]) if 'checkmark' in c]
    masks = list(csv.DictReader((DATA / 'm_case_mask.csv').open()))
    mask = {r['canonical_id']: r['M_B'] == 'True' for r in masks}
    assert len(mask) == 600 and sum(mask.values()) == 311
    bycell = defaultdict(list)
    for r in masks:
        bycell[r['task'], r['condition']].append(mask[r['canonical_id']])
    counts = list(csv.DictReader((DATA / 't1_counts.csv').open()))
    for r in counts:
        r['success'], r['n'] = int(r['success']), int(r['n'])
    identity = json.loads((ROOT / 'data/case_manifest_20261116/identity_inputs.json').read_text())
    t2_binding = {r['native_id'].lower(): r['canonical_id'] for r in identity['bindings'] if r['track'] == 'T2'}
    t2_membership = json.loads((ROOT / 'data/acwm_results_20261112/audit.json').read_text())['membership']
    assert len(t2_membership) == len(mask)
    for native_id, membership in t2_membership.items():
        assert ('M' in membership) == mask[t2_binding[native_id.lower()]]
    binding = {r['native_id'].lower(): r['canonical_id'] for r in identity['bindings'] if r['track'] == 'T3'}
    episodes = json.loads((ROOT / 'data/track_results_20261112/episodes.json').read_text())
    episodes += json.loads((ROOT / 'data/policy_results_20261115/episodes.json').read_text())
    policies = [r for r in episodes if r['model'] in T3]
    for r in policies:
        r['canonical_id'] = binding[r['case_id'].lower()]
        assert ('M' in r['tags']) == mask[r['canonical_id']]
    assert len([r for r in policies if r['model'] == 'OpenWAM']) == 598
    return tags, mask, bycell, counts, policies


def arrays(tags, mask, bycell, counts, policies, tag=None):
    tasks = sorted(tags)
    numerators, denominators = defaultdict(float), defaultdict(int)
    for r in counts:
        t, c = r['task'], r['condition']
        eligible = sum(bycell[t, c]) if tag == 'M' else r['n'] * (tag is None or tag in tags[t])
        success = r['success']
        if 0 < eligible < r['n']:
            # The sole mixed T1 cell has all five cases successful, so both
            # subsets' outcomes are exact despite aggregate-only refreshed data.
            assert (t, c) == ('set_button_colors', 'ID') and r['n'] == success == 5
            yes = eligible
        else:
            yes = success if eligible else 0
        for side, n, s in [(0, eligible, yes), (1, r['n'] - eligible, success - yes)]:
            key = r['model'], t, c, side
            numerators[key] += s
            denominators[key] += n
    for r in policies:
        if r['success'] is None:
            continue
        t, c = r['task'].lower(), r['setting']
        eligible = mask[r['canonical_id']] if tag == 'M' else tag is None or tag in tags[t]
        key = r['model'], t, c, 0 if eligible else 1
        numerators[key] += r['success']
        denominators[key] += 1
    values = np.full((len(T1 + T3), len(tasks), len(CONDITIONS), 2), np.nan)
    for mi, m in enumerate(T1 + T3):
        for ti, t in enumerate(tasks):
            for ci, c in enumerate(CONDITIONS):
                for side in [0, 1]:
                    key = m, t, c, side
                    if denominators[key]:
                        values[mi, ti, ci, side] = numerators[key] / denominators[key]
    return values, denominators


def aggregate(values, weights, keep=None):
    """Case means -> tasks within condition -> conditions -> models per track."""
    selected = list(range(12)) if keep is None else keep
    v = values[selected]
    num = np.einsum('bt,mtcs->bmcs', weights, np.nan_to_num(v))
    den = np.einsum('bt,mtcs->bmcs', weights, np.isfinite(v).astype(float))
    with np.errstate(divide='ignore', invalid='ignore'):
        scores = (num / den).mean(axis=2)
    a = [i for i, j in enumerate(selected) if j < len(T1)]
    b = [i for i, j in enumerate(selected) if j >= len(T1)]
    return 100 * (scores[:, a].mean(axis=1) - scores[:, b].mean(axis=1)), scores


def contrasts(values):
    n = values.shape[1]
    draws = np.random.default_rng(SEED).integers(n, size=(DRAWS, n))
    weights = np.array([np.bincount(d, minlength=n) for d in draws])
    point, scores = aggregate(values, np.ones((1, n)))
    samples, _ = aggregate(values, weights)
    valid = np.isfinite(samples).all(axis=1)
    samples = samples[valid]
    a, b = point[0]
    return dict(with_pp=float(a), without_pp=float(b), contrast_pp=float(a - b),
                with_ci95=np.quantile(samples[:, 0], [.025, .975]).tolist(),
                without_ci95=np.quantile(samples[:, 1], [.025, .975]).tolist(),
                contrast_ci95=np.quantile(samples[:, 0] - samples[:, 1], [.025, .975]).tolist(),
                defined_draws=int(valid.sum())), scores[0]


def compute():
    tags, mask, bycell, counts, policies = load()
    tasks = sorted(tags)
    full, _ = arrays(tags, mask, bycell, counts, policies)
    full = full[..., 0]
    assert np.isfinite(full).all()
    task_model = full.mean(axis=2)
    profiles, gaps = {}, {}
    for ti, t in enumerate(tasks):
        a, b = task_model[:5, ti].mean(), task_model[5:, ti].mean()
        profiles[t] = dict(T1=float(a), T3=float(b))
        alternatives = [100 * (np.delete(task_model[:5, ti], i).mean() - b) for i in range(5)]
        alternatives += [100 * (a - np.delete(task_model[5:, ti], i).mean()) for i in range(7)]
        gaps[t] = dict(gap_pp=float(100 * (a - b)), leave_one_model_out_range_pp=[min(alternatives), max(alternatives)])
    zero = [t for t in tasks if profiles[t]['T1'] == profiles[t]['T3'] == 0]
    result = {}
    for tag in 'GRFPSM':
        values, den = arrays(tags, mask, bycell, counts, policies, tag)
        r, scores = contrasts(values)
        support = np.isfinite(values).any(axis=(0, 2))
        r.update(tasks_with=int(support[:, 0].sum()), tasks_without=int(support[:, 1].sum()),
                 model_with_tsr_pct={m:float(100 * scores[i, 0]) for i, m in enumerate(T1 + T3)},
                 model_without_tsr_pct={m:float(100 * scores[i, 1]) for i, m in enumerate(T1 + T3)})
        lomo = {}
        for i, m in enumerate(T1 + T3):
            pt, _ = aggregate(values, np.ones((1, 24)), keep=[j for j in range(12) if j != i])
            lomo[m] = float(pt[0, 0] - pt[0, 1])
        r['leave_one_model_out_contrast_pp'] = lomo
        r['exclude_shared_zero_tasks'], _ = contrasts(values[:, [t not in zero for t in tasks]])
        result[tag] = r
    sources = ['data/capability_contrasts_20261127/t1_counts.csv',
               'data/capability_contrasts_20261127/m_case_mask.csv',
               'data/track_results_20261112/episodes.json',
               'data/policy_results_20261115/episodes.json',
               'data/case_manifest_20261116/identity_inputs.json',
               'data/acwm_results_20261112/audit.json',
               'tables/task_capability_mapping.tex']
    return dict(method=dict(case_selection='Each capability mask and its complement; M uses three equations / both buttons change.',
                            aggregation='Cases within task-condition, tasks within condition, conditions, models within track; all means equal-weighted at each stated level.',
                            bootstrap='Whole tasks resampled jointly across models, conditions and complementary subsets.',
                            seed=SEED, draws=DRAWS, interval='Pointwise descriptive 95% percentile interval.'),
                sources=[dict(path=p, sha256=hashlib.sha256((ROOT / p).read_bytes()).hexdigest()) for p in sources],
                profiles=profiles, task_gaps=gaps, tags=result,
                eligibility_fraction={t:{k:sum(bycell[t, c].count(True) for c in CONDITIONS) / 25 if k == 'M' else float(k in tags[t]) for k in 'GRFPSM'} for t in tasks})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    result = compute()
    serialized = json.dumps(result, indent=2, allow_nan=False) + '\n'
    if args.check:
        assert json.loads((DATA / 'analysis.json').read_text()) == result
        print('PASS: capability masks, complementary contrasts, task profiles and bootstrap reproduced.')
    else:
        (DATA / 'analysis.json').write_text(serialized)
    print(json.dumps({k: {f:v[f] for f in ['with_pp','without_pp','contrast_pp','contrast_ci95','tasks_with','tasks_without']} for k,v in result['tags'].items()}, indent=2))


if __name__ == '__main__':
    main()
