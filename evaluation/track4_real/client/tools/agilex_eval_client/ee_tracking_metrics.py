"""Offline comparison of requested EE targets with independent native feedback.

No ROS or hardware imports. The primary comparison always uses simultaneous
timestamps. A positive diagnostic lag compares target(t) with feedback(t+lag);
it explains possible tracking delay, never replaces the primary error report.
Positions are metres and rotations are proper 3x3 matrices in one arm's base
frame. Command FK is a target, not a measured pose.
"""

from numbers import Real

import numpy as np


TARGET_KINDS = ('original_model_target', 'ik_target', 'command_fk')


def _array(value, trailing_shape, name):
    data = np.asarray(value)
    if data.size == 0:
        return np.empty((0,) + trailing_shape, dtype=float)
    if data.dtype.kind not in 'fiu' or data.ndim != 1 + len(trailing_shape):
        raise ValueError('%s has invalid numeric shape' % name)
    if data.shape[1:] != trailing_shape:
        raise ValueError('%s has invalid shape %s' % (name, data.shape))
    return data.astype(float, copy=True)


def _series(times, positions, rotations, name):
    t = _array(times, (), name + ' times')
    p = _array(positions, (3,), name + ' positions')
    r = _array(rotations, (3, 3), name + ' rotations')
    if not (len(t) == len(p) == len(r)):
        raise ValueError('%s time/position/rotation counts differ' % name)
    valid = np.isfinite(t) & np.isfinite(p).all(axis=1) & np.isfinite(r).all(axis=(1, 2))
    candidates = np.flatnonzero(valid)
    if len(candidates):
        rr = r[candidates]
        orthogonal = np.max(np.abs(np.einsum('nji,njk->nik', rr, rr) - np.eye(3)), axis=(1, 2)) <= 1e-5
        proper = np.abs(np.linalg.det(rr) - 1.) <= 1e-5
        valid[candidates] &= orthogonal & proper
    return t, p, r, valid


def _stats(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return {'count': 0, 'mean': None, 'p50': None, 'p95': None,
                'max': None, 'rmse': None, 'na_reason': 'no_valid_matches'}
    return {'count': int(len(values)), 'mean': float(np.mean(values)),
            'p50': float(np.median(values)), 'p95': float(np.percentile(values, 95)),
            'max': float(np.max(values)), 'rmse': float(np.sqrt(np.mean(values ** 2))),
            'na_reason': None}


def _summarize(mask, matched, gaps, position, rotation):
    use = mask & matched
    count, total = int(np.sum(use)), int(np.sum(mask))
    thresholds = {}
    for threshold in (2, 5, 10):
        over = int(np.sum(position[use] > threshold))
        thresholds[str(threshold)] = {'count': over, 'denominator': count,
                                      'fraction': over / count if count else None}
    return {'target_count': total, 'matched_count': count,
            'unmatched_count': total - count,
            'coverage_fraction': count / total if total else None,
            'position_mm': _stats(position[use]), 'rotation_deg': _stats(rotation[use]),
            'match_gap_ms': _stats(gaps[use] * 1000),
            'position_exceeds_mm': thresholds}


def analyze_tracking(target_times, target_positions_m, target_rotations,
                     measured_times, measured_positions_m, measured_rotations, *,
                     target_kind, segments=None, max_match_gap_s=.02,
                     diagnostic_lag_ms=tuple(range(0, 121, 10))):
    """Return JSON-safe statistics, per-target matches, and lag diagnostics.

    Times must share one clock and coordinate frames must already match. Nearest
    feedback is used (ties prefer the earlier sample); feedback outside the
    measured time span or farther than ``max_match_gap_s`` is never extrapolated.
    Invalid/nonfinite feedback and invalid SO(3) rows remain unavailable rather
    than becoming zero error. Duplicate feedback times keep the first row.
    Segment labels label targets, not measured samples. Threshold denominators
    are matched target samples, not elapsed time or independent EE measurements.
    """
    if target_kind not in TARGET_KINDS:
        raise ValueError('target_kind must be one of %s' % (TARGET_KINDS,))
    if (isinstance(max_match_gap_s, bool) or not isinstance(max_match_gap_s, Real)
            or not np.isfinite(max_match_gap_s) or max_match_gap_s <= 0):
        raise ValueError('max_match_gap_s must be positive finite seconds')
    tt, tp, tr, tv = _series(target_times, target_positions_m, target_rotations, 'target')
    mt, mp, mr, mv = _series(measured_times, measured_positions_m, measured_rotations, 'measured')
    if segments is None:
        labels = ['all'] * len(tt)
    else:
        labels = list(segments)
        if len(labels) != len(tt) or any(not isinstance(s, str) or not s for s in labels):
            raise ValueError('segments must contain one nonempty string per target')
    # Keep invalid poses with valid timestamps in the nearest-neighbour index.
    # Choosing a farther good sample would hide a corrupt nearest feedback row.
    order = np.flatnonzero(np.isfinite(mt))
    order = order[np.argsort(mt[order], kind='stable')]
    if len(order):
        _, first = np.unique(mt[order], return_index=True)
        duplicate_count = int(len(order) - len(first))
        order = order[first]
    else:
        duplicate_count = 0
    index_times = mt[order]

    def compare(delay_s):
        indices = np.full(len(tt), -1, dtype=int)
        gaps = np.full(len(tt), np.nan)
        matched = np.zeros(len(tt), dtype=bool)
        reason = ['invalid_target' if not valid else 'no_measured_samples' for valid in tv]
        query = tt + delay_s
        if len(index_times):
            good_query = np.flatnonzero(tv)
            after = np.clip(np.searchsorted(index_times, query[good_query]), 0, len(order) - 1)
            before = np.maximum(after - 1, 0)
            chosen = np.where(np.abs(index_times[before] - query[good_query]) <=
                              np.abs(index_times[after] - query[good_query]), before, after)
            indices[good_query] = order[chosen]
            gaps[good_query] = np.abs(mt[indices[good_query]] - query[good_query])
            for i in good_query:
                if query[i] < index_times[0] or query[i] > index_times[-1]:
                    reason[i] = 'outside_measured_time_span'
                elif gaps[i] > max_match_gap_s:
                    reason[i] = 'feedback_gap_exceeded'
                elif not mv[indices[i]]:
                    reason[i] = 'invalid_measured_pose'
                else:
                    matched[i] = True
                    reason[i] = None
        position, rotation = np.full(len(tt), np.nan), np.full(len(tt), np.nan)
        selected = np.flatnonzero(matched)
        if len(selected):
            position[selected] = np.linalg.norm(tp[selected] - mp[indices[selected]], axis=1) * 1000
            cosine = (np.einsum('nij,nij->n', tr[selected], mr[indices[selected]]) - 1) / 2
            rotation[selected] = np.degrees(np.arccos(np.clip(cosine, -1., 1.)))
        return indices, gaps, matched, position, rotation, reason

    idx, gap, matched, position, rotation, reason = compare(0.)
    all_targets = np.ones(len(tt), dtype=bool)
    result = {
        'rule': 'ee_tracking_v1', 'target_kind': target_kind,
        'method': {'primary_time_shift_ms': 0, 'matching': 'nearest_native_feedback',
                   'max_match_gap_s': float(max_match_gap_s), 'position_unit': 'mm',
                   'rotation_unit': 'deg', 'rotation_distance': 'SO(3) geodesic',
                   'feedback_source': 'independent_native_EE_feedback',
                   'command_fk_is_measured': False, 'denominator': 'matched_target_samples',
                   'requires': 'same clock and arm base frame; native feedback is not external TCP metrology'},
        'inputs': {'target_count': len(tt), 'invalid_target_count': int(np.sum(~tv)),
                   'measured_count': len(mt), 'invalid_measured_count': int(np.sum(~mv)),
                   'duplicate_measured_time_count': duplicate_count},
        'overall': _summarize(all_targets, matched, gap, position, rotation),
        'by_segment': {label: _summarize(np.asarray(labels) == label, matched, gap, position, rotation)
                       for label in dict.fromkeys(labels)},
        'samples': [],
    }
    for i in range(len(tt)):
        j = int(idx[i])
        result['samples'].append({
            'target_index': i, 'segment': labels[i],
            'target_time_s': float(tt[i]) if np.isfinite(tt[i]) else None,
            'measured_index': j if j >= 0 else None,
            'measured_time_s': float(mt[j]) if j >= 0 else None,
            'match_gap_ms': float(gap[i] * 1000) if np.isfinite(gap[i]) else None,
            'matched': bool(matched[i]), 'na_reason': reason[i],
            'position_error_mm': float(position[i]) if matched[i] else None,
            'rotation_error_deg': float(rotation[i]) if matched[i] else None,
        })
    if diagnostic_lag_ms is not None:
        delays = list(diagnostic_lag_ms)
        if not delays or any(isinstance(d, bool) or not isinstance(d, Real)
                             or not np.isfinite(d) or d < 0 for d in delays):
            raise ValueError('diagnostic_lag_ms must be nonempty finite nonnegative values or None')
        delays = sorted(set(float(d) for d in delays) | {0.})
        comparisons = [compare(d / 1000) for d in delays]
        common = np.logical_and.reduce([c[2] for c in comparisons])
        sweep = [{'lag_ms': delay,
                  'matched_target_count_at_lag': int(np.sum(c[2])),
                  'common_target_count': int(np.sum(common)),
                  'position_mm': _stats(c[3][common]), 'rotation_deg': _stats(c[4][common])}
                 for delay, c in zip(delays, comparisons)]
        enough = int(np.sum(common)) >= 3
        dynamic = enough and np.max(np.linalg.norm(tp[common] - tp[common][0], axis=1)) > 1e-6
        best = min(sweep, key=lambda row: row['position_mm']['rmse']) if dynamic else None
        result['diagnostic_lag'] = {
            'note': 'Diagnostic only: target(t) vs feedback(t+lag). Includes execution and feedback caching; not network-only latency or corrected execution accuracy.',
            'selection': 'minimum position RMSE over the same matched targets at every lag',
            'common_target_count': int(np.sum(common)), 'sweep': sweep,
            'best_lag_ms': best['lag_ms'] if best else None,
            'na_reason': None if best else ('insufficient_common_samples' if not enough else 'no_dynamic_position_excitation'),
        }
    else:
        result['diagnostic_lag'] = None
    return result
