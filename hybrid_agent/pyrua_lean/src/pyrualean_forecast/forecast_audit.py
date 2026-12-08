"""Offline audit of v14 episodes: which forecasts were looked at, and how the real controls
issued afterwards compare with the compiled condition.  Read-only; never used online."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

TOLERANCE = 1e-8


def read_events(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def audit(episode_dir):
    root = Path(episode_dir); events = read_events(root / 'forecasts' / 'events.jsonl')
    forecasts = [e for e in events if e.get('type') == 'forecast']
    tools = [e for e in events if e.get('type') == 'native_tool']
    refusals = [e for e in events if e.get('type') == 'refused_after_forecast']
    controls = [e for e in events if e.get('type') == 'actual_control' and e['client_after'] == e['client_before'] + 1]
    by_step = {c['client_before']: c for c in controls}
    rows_out = []
    for f in forecasts:
        item = dict(forecast_id=f['forecast_id'], available=f['available'], anchor_step=f['anchor_step'],
                    hold_s=f.get('hold_s'), calls=len(f.get('calls') or []), covered_controls=f.get('covered_controls'))
        cell = (f.get('policy_cell') or {}).get('call_id')
        item['cell'] = cell
        # The cell that asked: did it also issue real controls after asking (blind execution)?
        asking = next((t for t in tools if (t.get('policy_cell') or {}).get('call_id') == cell or
                       f['forecast_id'] in (t.get('forecasts_in_cell') or [])), None)
        item['executed_in_same_cell'] = bool(asking and asking['client_after'] > f['anchor_step'])
        item['looked_at_before_acting'] = bool(f['available'] and not item['executed_in_same_cell'])
        item['refusals_after'] = sum(1 for e in refusals if e.get('forecast_id') == f['forecast_id'])
        item['refused_methods'] = [e.get('method') for e in refusals if e.get('forecast_id') == f['forecast_id']]
        if f['available'] and f.get('directory'):
            plan = np.load(Path(f['directory']) / 'plan.npz')['joint14'][:int(f['covered_controls'])]
            issued = []
            for i in range(len(plan)):
                c = by_step.get(f['anchor_step'] + i)
                if c is None:
                    break
                issued.append([v for arm in ('left', 'right') for key in (arm+'_arm_joint_state', arm+'_ee_joint_state') for v in c['issued'][key]])
            matched = 0
            for row, actual in zip(plan, issued):
                if float(np.max(np.abs(row - np.asarray(actual, dtype=float)))) > TOLERANCE:
                    break
                matched += 1
            item.update(compared_controls=len(issued), matching_prefix_controls=matched,
                        matching_prefix_fraction=(matched/len(plan)) if len(plan) else None,
                        first_divergence_control=(matched+1) if matched < len(issued) else None,
                        executed_at_all=bool(issued))
            # which native call followed the anchor (first stateful call after the forecast)
            following = next((t for t in tools if t['client_before'] <= f['anchor_step'] < t['client_after']), None)
            item['first_following_native_calls'] = [dict(tool=x['tool'], kwargs=x.get('kwargs')) for x in (following or {}).get('native_calls', [])
                                                    if x.get('stateful')][:3]
        rows_out.append(item)
    available = [r for r in rows_out if r['available']]
    summary = dict(n_forecasts=len(rows_out), n_available=len(available),
                   n_looked_at_before_acting=sum(r['looked_at_before_acting'] for r in rows_out),
                   n_refused_after_forecast=len(refusals),
                   n_followed_by_execution=sum(bool(r.get('executed_at_all')) for r in available),
                   mean_matching_prefix_fraction=(float(np.mean([r['matching_prefix_fraction'] for r in available
                        if r.get('matching_prefix_fraction') is not None])) if any(r.get('matching_prefix_fraction') is not None for r in available) else None),
                   native_tool_calls=len(tools), issued_controls=len(controls))
    return dict(version='native_forecast_audit_v14_1', episode=str(root), summary=summary, forecasts=rows_out)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    for episode in argv:
        value = audit(episode)
        (Path(episode) / 'forecast_audit.json').write_text(json.dumps(value, indent=2) + '\n')
        print(json.dumps(dict(episode=episode, **value['summary'])), flush=True)


if __name__ == '__main__':
    main()
