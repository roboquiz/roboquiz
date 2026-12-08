import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

SOURCE = Path(__file__).resolve().parents[1]/'Hy-Embodied-0.5-VLA'
sys.path.insert(0, str(SOURCE))
from hy_vla.data.benchmark2027_ee20 import sanitize_flow, masked_flow_mean, rot6d_to_wxyz, EE20Processor
from hy_vla.modeling_hy_vla import HyVLA, HyVLAFlowMatching


def test_real_native_flow_masks_noise_before_embedding():
    class Flow(torch.nn.Module):
        forward = HyVLAFlowMatching.forward
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(n_action_steps=3, tokenizer_max_length=4)
            self.action_out_proj = torch.nn.Identity()
            self.dual_tower = SimpleNamespace(forward=lambda **kw: ((None, kw['inputs_embeds'][1]), None, None, None))
        def embed_prefix(self, *args):
            return torch.zeros(1,1,32), torch.ones(1,1,dtype=torch.bool), torch.zeros(1,1,dtype=torch.bool), None, [], []
        def embed_suffix(self, state, x_t, time):
            self.xt = x_t
            return x_t, torch.ones(1,3,dtype=torch.bool), torch.zeros(1,3,dtype=torch.bool), None
        def _apply_visual_segment_mask(self, *args):
            pass
    f = Flow()
    m = torch.zeros(1,3,32,dtype=torch.bool)
    m[:,0,:20] = True
    a, n = torch.randn(1,3,32), torch.randn(1,3,32)
    def run(a, n):
        losses, _ = f(None, None, None, None, torch.zeros(1,32), a, n, torch.tensor([.4]), action_mask=m)
        return masked_flow_mean(losses, m), f.xt.clone()
    expected, xt = run(a, n)
    a[~m] = float('nan'); n[~m] = float('inf')
    actual, poisoned_xt = run(a, n)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert torch.equal(xt, poisoned_xt) and (xt[~m] == 0).all()


def test_missing_mask_is_rejected_by_native_policy():
    fake = SimpleNamespace(config=SimpleNamespace(ee20_absolute=True),
                           prepare_images=lambda b:(None,None), prepare_language=lambda b:(None,None,None),
                           prepare_state=lambda b:torch.zeros(1,32), prepare_action=lambda b:b['action'])
    with pytest.raises(ValueError, match='explicit action_mask'):
        HyVLA.forward(fake, {'action':torch.zeros(1,25,32)})


def test_masked_gradients_and_empty_batch():
    errors = torch.rand(2,25,32, requires_grad=True)
    mask = torch.zeros_like(errors, dtype=torch.bool)
    mask[0, :7, :20] = True
    masked_flow_mean(errors, mask).backward()
    assert torch.all(errors.grad[~mask] == 0)
    assert float(masked_flow_mean(errors, torch.zeros_like(mask))) == 0


def test_rotation_is_column_major_and_rejects_degeneracy():
    from scipy.spatial.transform import Rotation
    expected = Rotation.from_euler('xyz', [.3,-.7,1.1])
    r = expected.as_matrix()
    q = rot6d_to_wxyz(np.concatenate([r[:,0]*2, r[:,1]*3+r[:,0]*.2]))
    np.testing.assert_allclose(Rotation.from_quat(q[[1,2,3,0]]).as_matrix(), r, atol=1e-6)
    with pytest.raises(ValueError, match='Collinear'):
        rot6d_to_wxyz(np.array([1,0,0,2,0,0.]))


def test_population_stats_and_invalid_nan(tmp_path):
    import json
    stats = {k:dict(offset=[0.]*20, scale=[1.]*20) for k in ['action','observation.state']}
    p = tmp_path/'stats.json'; p.write_text(json.dumps(stats))
    proc = EE20Processor(p)
    a = np.ones((25,20), np.float32); mask = np.ones_like(a, bool)
    mask[-1] = False; a[-1] = np.nan
    out, m = proc.action(a, mask)
    assert out.shape == m.shape == (25,32) and np.isfinite(out).all()
    assert (out[~m] == 0).all() and not m[:,20:].any()
    with pytest.raises(ValueError, match='Wrong normalization'):
        EE20Processor(p, 'bad')


def test_native_export_of_zero_flat_views_and_tied_aliases(tmp_path):
    import safetensors.torch as st
    from hy_vla.benchmark2027_checkpoint import save_model_view_safe
    flat = torch.arange(60, dtype=torch.float32)
    model = torch.nn.Module()
    model.a = torch.nn.Parameter(flat[:12].reshape(3, 4))
    model.b = model.a
    model.c = torch.nn.Parameter(flat[12:24].reshape(3, 4))
    with pytest.raises(RuntimeError, match='entire storage'):
        st.save_model(model, str(tmp_path/'original.safetensors'))
    pointer = model.a.data_ptr()
    save_model_view_safe(model, tmp_path/'model.safetensors')
    target = torch.nn.Module()
    target.a = torch.nn.Parameter(torch.zeros(3, 4))
    target.b = target.a
    target.c = torch.nn.Parameter(torch.zeros(3, 4))
    st.load_model(target, str(tmp_path/'model.safetensors'), strict=True)
    assert model.a.data_ptr() == pointer and target.a.data_ptr() == target.b.data_ptr()
    for name, value in model.state_dict().items():
        torch.testing.assert_close(target.state_dict()[name], value, atol=0, rtol=0)


def test_triton_cache_is_process_private_and_idempotent(tmp_path, monkeypatch):
    import json
    import os
    import runpy
    import subprocess
    module = SOURCE/'hy_vla/_runtime_cache.py'
    monkeypatch.setenv('HYVLA_TRITON_CACHE_BASE', str(tmp_path))
    monkeypatch.delenv('HYVLA_TRITON_CACHE_OWNER', raising=False)
    configure = runpy.run_path(str(module))['configure_runtime_cache']
    parent = configure()
    assert configure() == parent
    # Reproduce DeepSpeed's fixed .tmp -> .pickle protocol concurrently.
    script = """import json,runpy,sys
configure=runpy.run_path(sys.argv[1])['configure_runtime_cache']
p=configure()
assert configure()==p
for _ in range(200):
 t=p/'Fp16Matmul_2d_kernel.pickle.tmp';t.write_text('cache')
 t.replace(p/'Fp16Matmul_2d_kernel.pickle')
print(json.dumps(str(p)))
"""
    children = [subprocess.Popen([sys.executable, '-c', script, str(module)],
                                env=dict(os.environ, RANK=str(i)), stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True) for i in range(16)]
    paths = []
    for child in children:
        stdout, stderr = child.communicate(timeout=30)
        assert child.returncode == 0, stderr
        paths.append(json.loads(stdout))
    assert len(set(paths)) == 16 and str(parent) not in paths
    assert all(Path(path).is_relative_to(tmp_path) for path in paths)
