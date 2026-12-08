import json
import pytest
import torch
from benchmark2027_inference import fixed_fp32_inference
from benchmark2027_qualify import predict

def test_inference_restores_training_backend_and_grad_mode():
    original=torch.backends.cudnn.benchmark
    torch.backends.cudnn.benchmark=True
    try:
        with fixed_fp32_inference():
            assert not torch.backends.cudnn.benchmark
            assert not torch.is_autocast_enabled()
            assert not torch.is_grad_enabled()
        assert torch.backends.cudnn.benchmark and torch.is_grad_enabled()
        with pytest.raises(RuntimeError):
            with fixed_fp32_inference():
                raise RuntimeError("restore on failure")
        assert torch.backends.cudnn.benchmark
    finally:
        torch.backends.cudnn.benchmark=original

def test_actual_predict_records_the_inference_context(tmp_path):
    class Probe(torch.nn.Module):
        def __init__(self):
            super().__init__();self.weight=torch.nn.Parameter(torch.ones(()))
        def generate_actions(self,**kwargs):
            assert not torch.backends.cudnn.benchmark and not torch.is_autocast_enabled()
            return torch.ones(1,30,20)
    model=Probe();old=torch.backends.cudnn.benchmark;torch.backends.cudnn.benchmark=True
    try:
        result=predict(model,{},tmp_path/"backend.json")
        assert result.shape==(1,30,20) and torch.backends.cudnn.benchmark
        actual=json.loads((tmp_path/"backend.json").read_text())
        assert actual["cudnn_benchmark"] is False and actual["cuda_autocast"] is False
        assert actual["model_weight_dtype"]=="torch.float32"
    finally:
        torch.backends.cudnn.benchmark=old
