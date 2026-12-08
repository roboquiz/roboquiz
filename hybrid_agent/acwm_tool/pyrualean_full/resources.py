"""Conservative union accounting for co-located goal-owned GPU processes."""
import json,time
from .config import RUN,LIMITS


def gpu_usage(now=None):
    now=now or time.time();groups={}
    for start in (RUN/"resource_sessions").glob("*.start.json"):
        a=json.loads(start.read_text());end=start.with_name(start.name.replace(".start.json",".release.json"))
        b=json.loads(end.read_text())["ended_unix"] if end.exists() else now
        groups.setdefault((a["gpu_uuid"],a["split"]),[]).append((a["started_unix"],b))
    seconds={"development":0.,"test":0.}
    for (_,phase),intervals in groups.items():
        merged=[]
        for a,b in sorted(intervals):
            if merged and a<=merged[-1][1]:merged[-1][1]=max(b,merged[-1][1])
            else:merged.append([a,b])
        seconds[phase]+=sum(b-a for a,b in merged)
    return dict(by_phase=seconds,total=sum(seconds.values()))


def check_budget(split):
    start=json.loads((RUN/"goal_manifest.json").read_text())["start_unix"]
    usage=gpu_usage()
    if time.time()-start>LIMITS["wall_seconds"]:raise RuntimeError("Goal wall-clock limit")
    if usage["total"]>=LIMITS["gpu_seconds"]:raise RuntimeError("Goal GPU allowance exhausted")
    if split=="development" and usage["by_phase"][split]>=LIMITS["development_gpu_seconds"]:
        raise RuntimeError("Development GPU allowance exhausted; preserve formal reserve")
    return usage
