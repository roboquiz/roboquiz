import pytest
from benchmark2027_throughput import make_probe_experiment
from benchmark2027_train import runtime_plan

def test_probe_is_exact_batch128_with_no_persistence(monkeypatch, tmp_path):
    for key, value in dict(DM05_TRAIN_WORLD_SIZE="8",DM05_GLOBAL_BATCH="128",DM05_MICROBATCH="16",WORLD_SIZE="8").items():
        monkeypatch.setenv(key,value)
    p=runtime_plan(8)
    assert p["microbatch"]==16 and p["accumulation_steps"]==1
    e=make_probe_experiment(tmp_path/"not_created")
    assert e.qualification_only
    assert e.trainer_config.save_strategy=="no"
    assert e.trainer_config.num_train_steps==30
    assert e.trainer_config.dataloader_num_workers==4
    assert e.trainer_config.per_device_train_batch_size==16
    assert e.trainer_config.gradient_accumulation_steps==1
    assert not (tmp_path/"not_created").exists()
    with pytest.raises(ValueError,match="exactly30"):
        make_probe_experiment(tmp_path/"nope",steps=60000)

def test_probe_cannot_silently_become_another_batch(monkeypatch,tmp_path):
    for key,value in dict(DM05_TRAIN_WORLD_SIZE="8",DM05_GLOBAL_BATCH="128",DM05_MICROBATCH="8",WORLD_SIZE="8").items():
        monkeypatch.setenv(key,value)
    with pytest.raises(ValueError,match="exactly8"):
        make_probe_experiment(tmp_path/"nope")
