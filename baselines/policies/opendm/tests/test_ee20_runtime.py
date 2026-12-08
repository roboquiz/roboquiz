import time
import pytest
import torch
from torch.utils.data import DataLoader
import benchmark2027_runtime as runtime

def stall(value):
    time.sleep(2)
    return value

def test_timeout_applies_to_actual_accelerate_base_dataloader():
    from accelerate import Accelerator
    from benchmark2027_train import trainer_class
    from opendm.trainer.trainer import DMTrainer
    from unittest.mock import patch
    prepared = Accelerator(cpu=True).prepare(DataLoader([1,2],num_workers=4))
    with patch.object(DMTrainer, "get_train_dataloader", return_value=prepared):
        trainer = object.__new__(trainer_class())
        result = trainer.get_train_dataloader()
    assert result is prepared
    assert result.base_dataloader.timeout == 180
    assert list(result)[0].item()==1

def test_stalled_worker_raises_instead_of_waiting_forever(monkeypatch):
    monkeypatch.setattr(runtime, "DATALOADER_TIMEOUT_SECONDS", 0.1)
    loader=runtime.bound_dataloader_wait(DataLoader([1],num_workers=1,collate_fn=stall))
    with pytest.raises(RuntimeError,match="timed out"):
        next(iter(loader))


def test_watchdog_covers_startup_stall_and_checkpoint_export(tmp_path):
    import json
    import os
    root=tmp_path
    assert runtime.stall_reason(root,0,1800) is None
    assert "startup" in runtime.stall_reason(root,0,1801)
    (root/"progress.json").write_text(json.dumps({"step":1,"unix":1000}))
    assert runtime.stall_reason(root,0,1900) is None
    assert "no optimizer progress" in runtime.stall_reason(root,0,1901)
    c=root/"checkpoint-5000.partial";c.mkdir()
    os.utime(c,(1900,1900))
    assert runtime.stall_reason(root,0,1901) is None
    assert "no optimizer progress" in runtime.stall_reason(root,0,3701)
