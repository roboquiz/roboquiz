"""CPU checks for the bounded GPU qualification harness itself."""
import ast
import importlib.util
from pathlib import Path
import numpy as np

P=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("gpu_qualification",P/"benchmark2027_qualify_gpu.py")
qualification=importlib.util.module_from_spec(spec)
spec.loader.exec_module(qualification)


def test_full_parameter_hash_checks_payload_not_just_shape():
    values={"head":{"kernel":np.arange(64,dtype=np.float32).reshape(2,32)}}
    assert qualification.tree_sha(values)==qualification.tree_sha(values)
    altered={"head":{"kernel":values["head"]["kernel"].copy()}}
    altered["head"]["kernel"][0,0]=7
    assert qualification.tree_sha(values)!=qualification.tree_sha(altered)


def test_qualification_has_no_optimizer_or_training_loop_calls():
    tree=ast.parse((P/"benchmark2027_qualify_gpu.py").read_text())
    forbidden={"train_step","init_train_state","apply_updates","create_optimizer"}
    calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call)]
    assert not any(isinstance(n.func,ast.Attribute) and n.func.attr in forbidden for n in calls)
    assert "_load_weights_and_validate" in (P/"benchmark2027_qualify_gpu.py").read_text()
    assert 'num_processes=2' in (P/"benchmark2027_qualify_gpu.py").read_text()


def test_qualification_identity_never_claims_training_started(tmp_path):
    class Args:
        out=tmp_path
        mode="cpu_harness"
    audit=qualification.Audit(Args(),0)
    assert not audit.record["training_started"]
    assert audit.record["optimizer_updates"]==0 and not audit.record["rollout_started"]
