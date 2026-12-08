"""New intervals add to a closed historical floor; no historical ledger is reset."""
from __future__ import annotations
from contextlib import contextmanager
import json
import os
from pathlib import Path
import time
import uuid

RUN = Path('./runs/evaluation')
PRIOR_RUNS = (
    Path('./runs/evaluation'),
    Path('./runs/evaluation'),
)
# v14 only: the user extended the original 1794043752 (2026-11-07 17:29:12 Beijing) deadline on
# 2026-11-07 ~16:36 Beijing ('延长并授权') to 1794130152, and on 2026-11-08 ~02:50 Beijing ('批 06 授权':
# 截止时间延后 4 小时) by a further 14400 s; see deadline_extension.v14_4_20261108.json in RUN.
DEADLINE_ORIGINAL = 1794043752
DEADLINE_V14_3 = 1794130152
DEADLINE_V14_4_B06 = 1794144552   # 2026-11-08 21:29:12 Beijing (batch 06 authorization)
# 2026-11-08 16:10 Beijing (user decision, relayed): 截止时间按两批实际需要延长并在 README 写明，不必再逐次请示 -- B (115 units, Ark
# inflight 4) and C (batch-06 remainder, gateway inflight 8) need about a day; deadline_extension.v14_4_20261108_b.json in RUN.
DEADLINE = 1794268800   # 2026-11-10 08:00:00 Beijing
# v14 only: the user raised the hard GPU cap on 2026-11-07 ~20:00 Beijing ('上调上限，备批 03') to 120 h for the AIHC
# scale-up batch, and on 2026-11-08 ~02:50 Beijing ('批 06 授权': GPU 累计上限由 120 h 提到 140 h) to 140 h for
# batch 06 (all 120 evaluation24 ID cases); the historical 100 h cap stays in every frozen earlier source and the
# 120 h cap in the v14.3 exports; see budget_cap_extension.v14_4_20261108.json in RUN. Development cap unchanged.
HARD_TOTAL_HOURS_ORIGINAL = 100
HARD_TOTAL_HOURS_V14_3 = 120
HARD_TOTAL_HOURS = 140
HARD_DEVELOPMENT_HOURS = 30
# 2026-11-08 16:10 Beijing (user decision, relayed): 不再设置我们自己的用量上限 -- the GPU-hour caps above become record-only: the
# ledger, intervals and write-once records are unchanged; admission and reserve checks no longer refuse (check_budget reports
# 'over_former_cap').  The wall deadline is still enforced.
GPU_CAPS_ENFORCED = False
HISTORICAL_GPU = {'development': 74959.83713126183, 'test': 117607.40311527252}
#: The simulator-side harness checkout (pyrualean_full, XPolicyLab, PyRUA-Lean submodules).  A parent may name a frozen copy with
#: PYRUALEAN_INFRA_ROOT (2026-11-08: the pour ID3 diagnostic / relaxation copies); the default is the original checkout, unchanged.
INFRA_DEFAULT = str(Path(__file__).resolve().parents[3] / 'acwm_tool')


def infra_root():
    value = os.environ.get('PYRUALEAN_INFRA_ROOT') or INFRA_DEFAULT
    if not Path(value, 'pyrualean_full').is_dir():
        raise ValueError(f'PYRUALEAN_INFRA_ROOT must contain a pyrualean_full package: {value!r}')
    return Path(value)


def write_once(path,value):
    """Publish complete JSON atomically across concurrent shared-filesystem readers."""
    path=Path(path);tmp=path.with_name('.'+path.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        tmp.write_text(json.dumps(value,indent=2)+'\n')
        os.link(tmp,path)  # Fails rather than overwriting a historical identity.
    finally:
        tmp.unlink(missing_ok=True)


def gpu_usage(now=None):
    now = time.time() if now is None else now
    groups = {}
    for root in (*PRIOR_RUNS, RUN):
        for p in (root/'resource_sessions').glob('*.start.json'):
            a = json.loads(p.read_text()); q = p.with_name(p.name.replace('.start.', '.release.'))
            end = json.loads(q.read_text())['ended_unix'] if q.exists() else now
            groups.setdefault((a['gpu_uuid'], a['split']), []).append((a['started_unix'],end))
    usage = dict(HISTORICAL_GPU)
    for (_, phase), rows in groups.items():
        merged = []
        for a,b in sorted(rows):
            if merged and a <= merged[-1][1]: merged[-1][1] = max(b,merged[-1][1])
            else: merged.append([a,b])
        usage[phase] += sum(b-a for a,b in merged)
    return dict(by_phase=usage, total=sum(usage.values()), deadline_unix=DEADLINE, hard_total_hours=HARD_TOTAL_HOURS, hard_development_hours=HARD_DEVELOPMENT_HOURS)


def check_budget(split, reserve_s=0):
    usage = gpu_usage()
    if time.time()+reserve_s >= DEADLINE:
        raise RuntimeError('Original cumulative wall deadline insufficient')
    over = []
    if usage['total']+reserve_s > HARD_TOTAL_HOURS*3600:
        over.append(f'total {HARD_TOTAL_HOURS} h')
    if split == 'development' and usage['by_phase'][split]+reserve_s > HARD_DEVELOPMENT_HOURS*3600:
        over.append(f'development {HARD_DEVELOPMENT_HOURS} h')
    if over and GPU_CAPS_ENFORCED:
        raise RuntimeError('Cumulative GPU-hour limit insufficient: ' + ', '.join(over))
    usage['over_former_cap'] = over
    usage['caps_enforced'] = GPU_CAPS_ENFORCED
    return usage


@contextmanager
def session(name, split, kind):
    if not os.environ.get('BENCHMARK_GPU_LEASE_ID'):
        raise RuntimeError('GPU work requires the allocated GPU owner lease')
    root = RUN/'resource_sessions'; root.mkdir(exist_ok=True)
    start = root/(name+'.start.json'); end = root/(name+'.release.json')
    value = dict(started_unix=time.time(),pid=os.getpid(),gpu_uuid=os.environ['BENCHMARK_GPU_UUID'],
                 split=split,kind=kind,lease_id=os.environ['BENCHMARK_GPU_LEASE_ID'])
    write_once(start,value)
    try:
        check_budget(split)
        yield value
    finally:
        write_once(end,dict(ended_unix=time.time(),pid=os.getpid(),
              gpu_uuid=value['gpu_uuid'],elapsed_gpu_seconds=time.time()-value['started_unix']))
