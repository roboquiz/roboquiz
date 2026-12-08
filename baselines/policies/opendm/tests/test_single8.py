import pytest
from benchmark2027_train import runtime_plan, recipe, make_experiment

@pytest.mark.parametrize("micro,accum", [(8,2),(4,4),(2,8),(1,16)])
def test_single_node128_batch_is_preserved_across_oom_backoff(monkeypatch,micro,accum):
    monkeypatch.setenv("DM05_TRAIN_WORLD_SIZE","8")
    monkeypatch.setenv("DM05_GLOBAL_BATCH","128")
    monkeypatch.setenv("DM05_MICROBATCH",str(micro))
    plan=runtime_plan(8)
    assert plan["fsdp_strategy"]=="FULL_SHARD"
    assert plan["microbatch"]==micro and plan["accumulation_steps"]==accum
    assert 8*micro*accum==128
    r=recipe()
    assert r["effective_batch"]==128 and r["distributed_world_size"]==8
    assert r["max_steps"]==60000 and r["save_steps"]==5000
    assert r["peak_lr"]==2.5e-5 and r["warmup_steps"]==1000 and r["decay_end"]==30000

def test_legacy16_default_and_invalid_combinations(monkeypatch):
    for key in ["DM05_TRAIN_WORLD_SIZE","DM05_GLOBAL_BATCH","DM05_MICROBATCH"]:
        monkeypatch.delenv(key,raising=False)
    plan=runtime_plan()
    assert plan["world_size"]==16 and plan["fsdp_strategy"]=="HYBRID_SHARD"
    assert plan["microbatch"]==4 and plan["accumulation_steps"]==4 and plan["global_batch"]==256
    monkeypatch.setenv("DM05_TRAIN_WORLD_SIZE","8")
    monkeypatch.setenv("DM05_GLOBAL_BATCH","128")
    monkeypatch.setenv("DM05_MICROBATCH","3")
    with pytest.raises(ValueError):runtime_plan()
    with pytest.raises(ValueError):runtime_plan(4)

def test_single8_qualification_uses_formal_four_worker_path(monkeypatch,tmp_path):
    monkeypatch.setenv("DM05_TRAIN_WORLD_SIZE","8")
    monkeypatch.setenv("DM05_GLOBAL_BATCH","128")
    monkeypatch.setenv("DM05_MICROBATCH","8")
    monkeypatch.setenv("WORLD_SIZE","8")
    exp=make_experiment(tmp_path/"not_created",qualification_steps=2)
    assert exp.trainer_config.per_device_train_batch_size==8
    assert exp.trainer_config.gradient_accumulation_steps==2
    assert exp.trainer_config.dataloader_num_workers==4
    assert exp.trainer_config.dataloader_persistent_workers
    assert exp.trainer_config.dataloader_prefetch_factor==2
