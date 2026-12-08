"""Small contract, no numpy/torch imports required to plan."""
from pathlib import Path
from .artifacts import load, read, checked
from .registry import METRICS

PUBLIC_KEYS = {"id","task","role","rgb","rgb_sha256","times","times_sha256",
               "shape","dtype","rgb_array_sha256","times_array_sha256","status","reason"}
def public_input(item):
    return {k:v for k,v in item.items() if k in PUBLIC_KEYS}

def spec_load(path):
    spec=read(path)
    if spec["schema_version"] != "acwm_pipeline_spec_v1": raise ValueError("spec version")
    if not set(spec["metrics"]) <= METRICS.keys(): raise ValueError("unregistered metric")
    for name in ("run","output_root","dataset","cpu_python","gpu_python"):
        if not Path(spec[name]).is_absolute(): raise ValueError("absolute path required: "+name)
    for x in list(spec["bindings"].values())+[spec["claim"],spec["assets"],spec["sam_config"],spec["frozen_contract"]]:
        checked(x)
    frozen=load(spec["frozen_contract"])
    protocol=spec["protocol"]
    for k in ("tau","floor","window_pairs","stride_pairs"):
        if protocol[k]!=frozen["B2"][k]: raise ValueError("frozen B2 parameter changed: "+k)
    if protocol["eta"]!=frozen["A1_A2_A5"]["eta"] or protocol["gamma"]!=frozen["A6"]["gamma"]:
        raise ValueError("frozen A parameter changed")
    ids=[(t,e) for t,c in spec["tasks"].items() for e in c["episodes"]]
    if len(ids)!=len(set(ids)): raise ValueError("duplicate sample")
    for task,cfg in spec["tasks"].items():
        if cfg["adapter"]!="curated_v3": raise ValueError("unsupported adapter")
        if cfg["profile"]!=spec["profile"]["id"]: raise ValueError("profile mismatch")
        if cfg["subset"] not in ("clean","indomain"): raise ValueError("unregistered subset")
    return spec

def validate_rgb_time(video,times,profile):
    import numpy as np
    if video.dtype!=np.uint8 or video.ndim!=4 or video.shape[-1]!=3:
        raise ValueError("THWC uint8 RGB required")
    if tuple(video.shape)!=(profile["frame_count"],profile["height"],profile["width"],3):
        raise ValueError("profile shape")
    if times.shape!=(len(video),) or not np.isfinite(times).all():
        raise ValueError("one finite real time per frame")
    if not np.allclose(np.diff(times),profile["dt"],atol=profile["time_tolerance"],rtol=0):
        raise ValueError("irregular or incorrect dt")
    if abs(float(times[0])-profile["start_seconds"])>profile["time_tolerance"]:
        raise ValueError("wrong start time")

def expected_windows(frame_count,protocol):
    return len(range(0,frame_count-1-protocol["window_pairs"]+1,protocol["stride_pairs"]))
