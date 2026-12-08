"""Read-only same-context reload audit; keeps cross-run mismatch evidence."""
from __future__ import annotations
import argparse
from pathlib import Path
import hashlib
import json
import numpy as np
import benchmark2027_qualify_gpu as q


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument("--out",required=True)
    p.add_argument("--runtime",required=True)
    p.add_argument("--source-snapshot",required=True)
    p.add_argument("--old-checkpoint",required=True)
    p.add_argument("--new-checkpoint",required=True)
    p.add_argument("--reference",required=True)
    p.add_argument("--population",default="official26")
    args=p.parse_args()
    args.mode="reload_comparison"
    from benchmark2027_runtime import ensure_bootstrap
    ensure_bootstrap(Path(args.runtime)/"numerics"/"reload_comparison")
    audit=q.Audit(args,0)
    try:
        q.hardware_identity(audit,1)
        old,new=Path(args.old_checkpoint),Path(args.new_checkpoint)
        audit.record["old_checkpoint"]=q.verify_checkpoint(old)
        audit.record["new_checkpoint"]=q.verify_checkpoint(new)
        def sha(path):
            h=hashlib.sha256()
            with path.open("rb") as f:
                for b in iter(lambda:f.read(16*1024*1024),b""):h.update(b)
            return h.hexdigest()
        deployment=[Path("model.safetensors"),Path("config.json"),Path("processor_config.json")]
        deployment += [p.relative_to(old) for tree in ("tokenizer","assets") for p in (old/tree).rglob("*") if p.is_file()]
        equal={str(name):sha(old/name)==sha(new/name) for name in deployment}
        assert all(equal.values())
        audit.record["deployment_assets_byte_identical"]=equal
        fixed=q.load_fixed(Path(args.reference)/"fixed_observation.npz")
        noise=np.load(Path(args.reference)/"fixed_noise.npy",allow_pickle=False)
        expected=np.load(Path(args.reference)/"reference_actions.npy",allow_pickle=False)
        c=q.config_for(args,"reload")
        old_policy=audit.phase("native_old_checkpoint_reload",lambda:q.reload_policy(c,old))
        import jax, os
        from benchmark2027_runtime import fingerprint, freeze_or_check
        if os.environ["PI05_NUMERICS_MODE"] != "replay":
            raise RuntimeError("Cross-run comparison requires a frozen numerical replay profile")
        freeze_or_check(fingerprint(old_policy,old_policy._input_transform(jax.tree.map(lambda x:x,fixed)),noise),
                        audit.record["numerical_runtime"],audit.stage)
        old_action=audit.phase("old_checkpoint_fixed_inference",lambda:old_policy.infer(fixed,noise=noise)["actions"])
        old_repeat=audit.phase("old_checkpoint_repeat_inference",lambda:old_policy.infer(fixed,noise=noise)["actions"])
        new_policy=audit.phase("native_new_checkpoint_reload",lambda:q.reload_policy(c,new))
        new_action=audit.phase("new_checkpoint_fixed_inference",lambda:new_policy.infer(fixed,noise=noise)["actions"])
        new_repeat=audit.phase("new_checkpoint_repeat_inference",lambda:new_policy.infer(fixed,noise=noise)["actions"])
        for name,value in (("old",old_action),("old_repeat",old_repeat),("new",new_action),("new_repeat",new_repeat)):
            np.save(audit.stage/(name+"_actions.npy"),value,allow_pickle=False)
        def error(a,b):return float(np.max(np.abs(a-b)))
        audit.record["comparison"]=dict(
            old_repeat_max_abs=error(old_action,old_repeat),
            new_repeat_max_abs=error(new_action,new_repeat),
            same_process_old_vs_new_max_abs=error(old_action,new_action),
            cross_run_old_vs_original_max_abs=error(old_action,expected),
            cross_run_new_vs_original_max_abs=error(new_action,expected),
            tolerance=dict(rtol=1e-5,atol=1e-5),
            cross_run_old_strict_pass=bool(np.allclose(old_action,expected,rtol=1e-5,atol=1e-5)),
            cross_run_new_strict_pass=bool(np.allclose(new_action,expected,rtol=1e-5,atol=1e-5)))
        audit.record["old_bridge"]=q.check_action(old_action)
        audit.record["new_bridge"]=q.check_action(new_action)
        audit.save()
        np.testing.assert_allclose(old_action,old_repeat,rtol=1e-5,atol=1e-5)
        np.testing.assert_allclose(new_action,new_repeat,rtol=1e-5,atol=1e-5)
        np.testing.assert_allclose(old_action,new_action,rtol=1e-5,atol=1e-5)
        audit.record["status"]="PASS_SAME_CONTEXT"
        audit.record["cross_run_reference_is_diagnostic"]=True
        audit.record["scope"]="Same-context persistence parity; original failed cross-run assertion remains FAIL in attempt2/reload"
        audit.save()
        audit.event("reload_comparison_complete",status=audit.record["status"],comparison=audit.record["comparison"])
    except BaseException:
        import traceback
        audit.record["status"]="FAIL"
        audit.record["original_failure"]=traceback.format_exc()
        audit.save()
        raise


if __name__=="__main__":
    main()
