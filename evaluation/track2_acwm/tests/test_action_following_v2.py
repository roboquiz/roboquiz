import ast
import inspect
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from acwm_eval import action_following_v2 as m

def poses(n=5):
    one = np.r_[np.zeros(3), [1,0,0,0,1,0], np.zeros(3), [1,0,0,0,1,0]]
    return np.tile(one, (n,1)), np.arange(n)*.24

def test_units_and_raw_columns_independent_scipy():
    a,t=poses(); b=a.copy(); b[:,0]=.01
    b[:,12:]=Rotation.from_euler("z",90,degrees=True).as_matrix()[:,:2].T.ravel()
    s,v=m.compare(a,b,t,t)
    assert s["arms"]["left"]["position"]["all_frame_metrics"]["MAE_mm"]==10
    np.testing.assert_allclose(v["rotation_deg"][:,1],90)
    assert m.independent_audit(a,b,v)=="PASS"

def test_no_time_warp_or_initial_frame_leak():
    a,t=poses(); b=a.copy();b[0,0]=100
    s,v=m.compare(a,b,t,t)
    assert np.all(v["position_mm"]==0) and s["N_arm_frames"]==8
    with pytest.raises(ValueError):m.compare(a,b,t,t+.01)

def test_invalid_retains_denominator_and_position_separate():
    a,t=poses();b=a.copy();b[2,3:9]=0;b[3,9]=np.nan
    s,v=m.compare(a,b,t,t)
    assert s["N_arm_frames"]==8
    assert s["arms"]["left"]["position"]["N_valid"]==4
    assert s["arms"]["left"]["rotation"]["N_invalid"]==1
    assert s["arms"]["left"]["rotation"]["all_frame_metrics"]["MAE_deg"] is None
    assert s["arms"]["right"]["position"]["N_invalid"]==1
    assert np.isnan(v["rotation_deg"][1,0])

def test_extreme_finite_outputs_not_filtered_or_clipped():
    a,t=poses();b=a.copy();b[:,0]=1000
    s,v=m.compare(a,b,t,t)
    assert s["arms"]["left"]["position"]["all_frame_metrics"]["MAE_mm"]==1e6
    assert v["position_valid"].all()

def test_no_gate_or_quality_dependency():
    tree=ast.parse(inspect.getsource(m))
    imports=[n.module or "" for n in ast.walk(tree) if isinstance(n,ast.ImportFrom)]
    assert not any("gate" in name for name in imports)
    assert "decisions" not in inspect.signature(m.compare).parameters
