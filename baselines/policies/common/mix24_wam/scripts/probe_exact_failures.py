"""Reproduce exact failed video windows, with per-native-call watchdogs.

Tests video I/O/decode only: this does not reproduce model/CUDA/FSDP or
the original long-lived DataLoader history. Both fork and spawn are tested.
"""
import argparse
from datetime import timedelta
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import socket
import sys
import tempfile
import time
import traceback

HERE = Path(__file__).resolve().parent
TARGETS = [(457062, 'cam_left_wrist'), (571515, 'cam_high')]


def worker(conn, cases, repeats, raw_hash):
    """One long-lived worker; parent owns timeout and can stop only its children."""
    try:
        import av
        import numpy as np
        for repeat in range(repeats):
            for case in cases:
                start = time.monotonic()
                def event(stage, **extra):
                    conn.send({'kind': 'stage', 'stage': stage, 'case': case['index'],
                               'repeat': repeat, 'monotonic': time.monotonic(), **extra})
                path = case['path']
                times = np.asarray(case['times'], np.float64)
                if raw_hash:
                    event('raw_read_sha256')
                    with open(path, 'rb') as f:
                        raw_digest = hashlib.file_digest(f, 'sha256').hexdigest()
                    conn.send({'kind': 'hash', 'case': case['index'], 'sha256': raw_digest})
                event('av.open')
                with av.open(path) as container:
                    stream = container.streams.video[0]
                    stream.thread_type = 'AUTO'
                    stream.codec_context.thread_count = 2
                    conn.send({'kind': 'codec', 'case': case['index'], 'codec': stream.codec_context.name,
                               'width': stream.codec_context.width, 'height': stream.codec_context.height,
                               'time_base': str(stream.time_base), 'av_version': av.__version__,
                               'libraries': {k: list(v) for k, v in av.library_versions.items()}})
                    event('seek', target_seconds=float(times[0]))
                    container.seek(max(0, int((times[0] - 0.1) / stream.time_base)), stream=stream)
                    decoded, stamps = [], []
                    iterator = iter(container.decode(stream))
                    n = 0
                    while True:
                        event('decode_next', decoded=n)
                        try:
                            frame = next(iterator)
                        except StopIteration:
                            break
                        n += 1
                        stamp = float(frame.time)
                        if stamp >= times[0] - 0.021:
                            event('frame_to_rgb', decoded=n, timestamp=stamp)
                            stamps.append(stamp)
                            decoded.append(frame.to_ndarray(format='rgb24'))
                        if stamp > times[-1] + 0.021:
                            break
                    event('container_close', decoded=n)
                event('validate')
                if not stamps:
                    raise ValueError(f'No frames decoded: {path}')
                distances = np.abs(times[:, None] - np.asarray(stamps)[None])
                nearest = distances.argmin(axis=1)
                max_error = float(distances[np.arange(len(times)), nearest].max())
                if max_error > 0.021 or len(set(nearest.tolist())) != len(times):
                    raise ValueError(f'Bad timestamps: max_error={max_error} nearest={nearest.tolist()}')
                conn.send({'kind': 'case_done', 'case': case['index'], 'repeat': repeat, 'monotonic': time.monotonic(),
                           'seconds': round(time.monotonic()-start, 4), 'max_timestamp_error': max_error,
                           'frames_decoded': n, 'selected_frames': len(nearest)})
        conn.send({'kind': 'done'})
    except BaseException:
        try:
            conn.send({'kind': 'error', 'traceback': traceback.format_exc()})
        except (BrokenPipeError, OSError):
            pass
    finally:
        conn.close()


def build_cases():
    # Reuse the actual training metadata/timestamp/window computation.
    import numpy as np
    sys.path.insert(0, str(HERE))
    from mix24_train import MixDataset
    root = Path(os.environ['MIX_DATA'])
    ds = MixDataset(root, root / 'meta/consumption_stats_ee20_affine.v1.json')
    cases = []
    for index, camera in TARGETS:
        j = int(np.searchsorted(ds.cumulative, index, side='right'))
        start = index - (int(ds.cumulative[j-1]) if j else 0)
        ep = ds.selected[j]
        rows = ds.episode_rows(ep)
        key = f'observation.images.{camera}'
        times = rows['timestamp'][start + ds.video_offsets] + float(ep[f'videos/{key}/from_timestamp'])
        cases.append(dict(index=index, episode=int(ep['episode_index']), scene=ep['_scene'],
                          start=start, camera=camera, path=str(ds.video_path(ep, camera)),
                          times=[float(t) for t in times]))
    return cases


def run_phase(method, count, repeats, cases, timeout, raw_hash, out):
    ctx = mp.get_context(method)
    processes = []
    for i in range(count):
        parent, child = ctx.Pipe(duplex=False)
        p = ctx.Process(target=worker, args=(child, cases, repeats, raw_hash), name=f'{method}-{i}')
        p.start()
        child.close()
        processes.append({'id': i, 'process': p, 'pipe': parent, 'last': {'stage': 'worker_start'},
                          'last_change': time.monotonic(), 'done': False, 'error': None, 'timings': {}})
    results, hashes, codecs = [], {}, {}
    while any(not x['done'] for x in processes):
        now = time.monotonic()
        for x in processes:
            if x['done']:
                continue
            try:
                while x['pipe'].poll():
                    msg = x['pipe'].recv()
                    kind = msg['kind']
                    if kind == 'stage':
                        if 'monotonic' in x['last']:
                            name = x['last']['stage']
                            x['timings'][name] = x['timings'].get(name, 0.0) + max(0.0, msg['monotonic'] - x['last']['monotonic'])
                        x['last'], x['last_change'] = msg, time.monotonic()
                    elif kind == 'case_done':
                        if 'monotonic' in x['last']:
                            name = x['last']['stage']
                            x['timings'][name] = x['timings'].get(name, 0.0) + max(0.0, msg['monotonic'] - x['last']['monotonic'])
                        results.append({'worker': x['id'], **msg, 'stage_seconds': dict(x['timings'])})
                        x['last'], x['timings'] = {'stage': 'between_cases'}, {}
                    elif kind == 'hash':
                        hashes[str(msg['case'])] = msg['sha256']
                    elif kind == 'codec':
                        codecs[str(msg['case'])] = msg
                    elif kind == 'error':
                        x['error'], x['done'] = msg['traceback'], True
                    elif kind == 'done':
                        x['done'] = True
            except EOFError:
                if not x['done']:
                    x['error'], x['done'] = 'Worker pipe closed without a completion record', True
            if not x['done'] and time.monotonic() - x['last_change'] > timeout:
                x['error'] = f"Timeout after {timeout}s at {x['last']}"
                x['done'] = True
                print(f"[TIMEOUT] mode={method} worker={x['id']} {x['error']}", flush=True)
            elif not x['done'] and not x['process'].is_alive():
                # Drain a final result on the next poll; a short grace avoids
                # mistaking normal pipe delivery for unexpected termination.
                x.setdefault('dead_since', now)
                if now-x['dead_since'] > 2:
                    x['error'], x['done'] = f"Worker exited {x['process'].exitcode} without result", True
        time.sleep(0.02)
    for x in processes:
        p = x['process']
        if p.is_alive() and x['error']:
            p.terminate()
        p.join(timeout=3)
        if p.is_alive():
            p.kill()
            p.join(timeout=3)
        x['pipe'].close()
    errors = [{'worker': x['id'], 'error': x['error'], 'last': x['last']} for x in processes if x['error']]
    if len(results) != count * repeats * len(cases) and not errors:
        errors.append({'worker': None, 'error': 'Worker completion count mismatch'})
    summary = {'phase': method, 'workers': count, 'repeats': repeats, 'completed_cases': len(results),
               'expected_cases': count * repeats * len(cases), 'errors': errors, 'results': results,
               'hashes': hashes, 'codecs': codecs}
    label = 'raw' if raw_hash else 'decode'
    (out / f'{method}_{count}_{label}_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    for item in sorted(results, key=lambda item: item['seconds'], reverse=True)[:2]:
        timings = {name: round(value, 4) for name, value in item['stage_seconds'].items()}
        print(f"[TIMING] mode={method} worker={item['worker']} sample={item['case']} total={item['seconds']}s stages={json.dumps(timings)}", flush=True)
    print(f"[PHASE {'FAIL' if errors else 'PASS'}] mode={method} workers={count} completed={len(results)}/{summary['expected_cases']} errors={len(errors)}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--distributed', action='store_true')
    args = parser.parse_args()
    rank = int(os.environ.get('RANK', '0'))
    root = Path(os.environ['EXACT_OUTPUT_ROOT'])
    root.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix=f'node{rank}_{socket.gethostname()}_', dir=root))
    print(f'[OUTPUT] node={rank} directory={out}', flush=True)
    print('[CASES] Resolving exact samples via the same MixDataset metadata as training', flush=True)
    cases = build_cases()
    (out / 'cases.json').write_text(json.dumps(cases, indent=2) + '\n')
    for case in cases:
        print('[CASE] ' + json.dumps(case, ensure_ascii=False), flush=True)
    dist = None
    if args.distributed:
        import torch.distributed as dist
        dist.init_process_group('gloo', timeout=timedelta(minutes=15))
        dist.barrier()
    timeout = int(os.environ['EXACT_TIMEOUT'])
    count = int(os.environ['EXACT_WORKERS'])
    repeats = int(os.environ['EXACT_REPEATS'])
    summaries = []
    for method, n, rep, raw in [('spawn', 1, 1, True), ('fork', count, repeats, False),
                                 ('spawn', count, repeats, False)]:
        if dist:
            dist.barrier()
        print(f'[START] node={rank} method={method} workers={n} repeats={rep}', flush=True)
        summaries.append(run_phase(method, n, rep, cases, timeout, raw, out))
    report = {'rank': rank, 'host': socket.gethostname(), 'output': str(out),
              'phases': [{'phase': s['phase'], 'workers': s['workers'], 'errors': s['errors'],
                          'hashes': s['hashes'], 'codecs': s['codecs'] if s['workers'] == 1 else {}} for s in summaries]}
    if dist:
        reports = [None] * dist.get_world_size()
        dist.all_gather_object(reports, report)
        same_hash = all(r['phases'][0]['hashes'] == reports[0]['phases'][0]['hashes'] for r in reports)
        same_codec = all(r['phases'][0]['codecs'] == reports[0]['phases'][0]['codecs'] for r in reports)
        if rank == 0:
            print('[THREE NODE SUMMARY] ' + json.dumps(reports, ensure_ascii=False), flush=True)
            print(f'[CROSS NODE] exact_video_sha256_match={same_hash} codec_and_library_match={same_codec}', flush=True)
        dist.destroy_process_group()
        ok = same_hash and same_codec and all(not p['errors'] for r in reports for p in r['phases'])
    else:
        ok = all(not p['errors'] for p in report['phases'])
    print('[DONE] ' + ('PASS: sampled cases decoded; this does not prove training is fixed' if ok
                       else 'FAIL: examine phase error and last recorded stage'), flush=True)
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
