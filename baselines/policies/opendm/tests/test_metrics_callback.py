import json
import time
from types import SimpleNamespace

import torch
from transformers import Trainer, TrainerControl, TrainerState, TrainingArguments

from benchmark2027_runtime import make_metrics_callback
from opendm.trainer.trainer import DMTrainer


def test_official_dmtrainer_log_reaches_jsonl_with_native_step(tmp_path):
    # Exercise the real upstream log/callback dispatch that failed on A800.
    trainer = object.__new__(DMTrainer)
    Trainer.__init__(
        trainer, model=torch.nn.Linear(1, 1),
        args=TrainingArguments(output_dir=str(tmp_path), use_cpu=True,
                               report_to=[], disable_tqdm=True),
        callbacks=[make_metrics_callback(tmp_path)],
    )
    trainer.loss_cache = {"fm_loss": 1.97}
    trainer.state.global_step = 1
    trainer.log({"loss": 1.581}, start_time=time.time())
    trainer.state.global_step = 2
    trainer.log({"loss": 1.4}, start_time=time.time())
    records = [json.loads(x) for x in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert [r["step"] for r in records] == [1, 2]
    assert records[0]["loss"] == 1.581 and records[0]["fm_loss"] == 1.97
    assert all(isinstance(r["unix"], float) for r in records)


def test_callback_preserves_logs_and_prefers_authoritative_state(tmp_path):
    callback = make_metrics_callback(tmp_path)
    logs = {"step": 999, "unix": 0, "loss": 1.2}
    callback.on_log(SimpleNamespace(process_index=0), TrainerState(global_step=7),
                    TrainerControl(), logs=logs)
    result = json.loads((tmp_path / "metrics.jsonl").read_text())
    assert result["step"] == 7 and result["unix"] > 0 and result["loss"] == 1.2
    assert logs == {"step": 999, "unix": 0, "loss": 1.2}


def test_other_rank_and_empty_logs_do_not_create_metrics(tmp_path):
    callback = make_metrics_callback(tmp_path)
    state = TrainerState(global_step=1)
    callback.on_log(SimpleNamespace(process_index=1), state, TrainerControl(), logs={"step": 1})
    callback.on_log(SimpleNamespace(process_index=0), state, TrainerControl(), logs={})
    assert not (tmp_path / "metrics.jsonl").exists()
