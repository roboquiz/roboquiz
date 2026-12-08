"""Lazy binding only; fixed implementations stay byte-for-byte unchanged."""
def controls(video,name):
    import numpy as np
    if name=="original": return video
    if name=="static": return np.repeat(video[:1],len(video),axis=0)
    if name=="delay": return np.concatenate([video[:1],video[:-1]],axis=0)
    raise ValueError("unregistered control")

def make_reader(name,spec):
    from .artifacts import load
    if name=="mask":
        from acwm_eval.sam2_gt_reader import EstimatedGTMaskReader
        from .artifacts import checked,read
        cfg=load(spec["sam_config"])
        qual=read(checked({"path":cfg["qualification"],"sha256":cfg["qualification_sha256"]}))
        return EstimatedGTMaskReader(qual,cfg["weight"])
    assets=load(spec["assets"])
    if name=="flow":
        from acwm_eval.openloop_b_readers import DPFlowReader
        return DPFlowReader(assets)
    from acwm_eval.openloop_readers import JepaReader,VFIReader,DinoReader,DynamicRaftReader
    arena=assets["sources"]["worldarena"]["root"]
    if name=="A3": return JepaReader(assets)
    if name=="A4": return VFIReader(assets,arena)
    if name=="A6": return (DinoReader(assets),DynamicRaftReader(assets,arena))
    raise ValueError("unsupported reader")
