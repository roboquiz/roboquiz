"""Build an OpenWAM deployment-compatible, non-destructive EE20 stats file."""
import argparse
import json
from pathlib import Path

import numpy as np

ROTATION = [3, 4, 5, 6, 7, 8, 13, 14, 15, 16, 17, 18]
GRIPPER = [9, 19]


def build(source):
    payload = json.loads(Path(source).read_text())
    result = {}
    for name, key in (('eef', 'action'), ('eef_state', 'observation.state')):
        values = {}
        for field in ('min', 'max', 'mean', 'std'):
            values[field] = np.asarray(payload[key][field], dtype=np.float32).copy()
            if values[field].shape != (20,) or not np.isfinite(values[field]).all():
                raise ValueError(f'Invalid {key}.{field} statistics')
        values['min'][ROTATION], values['max'][ROTATION] = -1, 1
        values['min'][GRIPPER], values['max'][GRIPPER] = 0, 1
        if np.any(values['max'] < values['min']):
            raise ValueError(f'Invalid min/max for {key}')
        result[name] = values
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', required=True)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    desired = build(args.source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        existing = np.load(args.output, allow_pickle=True).item()
        if not all(np.array_equal(desired[k][f], existing[k][f])
                   for k in desired for f in desired[k]):
            raise FileExistsError(f'Existing stats differ; choose a new output: {args.output}')
    else:
        # Exclusive create prevents concurrent/accidental overwrites.
        with args.output.open('xb') as stream:
            np.save(stream, desired, allow_pickle=True)
    print(f'[STATS] {args.output} (EE20 min-max, rot6d identity, gripper [0,1])', flush=True)


if __name__ == '__main__':
    main()
