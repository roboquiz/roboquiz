"""Keep sample order, masks and pixels identical when splitting loader work."""
import dataclasses
import numpy as np
import pytest

from openpi.training import config, data_loader


class IndexDataset:
    def __len__(self):
        return 70
    def __getitem__(self, index):
        return {"index": np.int64(index), "window": np.arange(50, dtype=np.float32) + index}


@pytest.mark.parametrize("workers", [0, 2])
def test_split_loader_preserves_order_and_epoch_drop(workers):
    def collect(chunk):
        loader=data_loader.TorchDataLoader(
            IndexDataset(), local_batch_size=16, loader_batch_size=chunk,
            num_batches=12, num_workers=workers, seed=0, shuffle=True, framework="pytorch")
        try:
            return [{key: value.numpy().copy() for key,value in batch.items()} for batch in loader]
        finally:
            it=getattr(loader.torch_loader,"_iterator",None)
            if it is not None: it._shutdown_workers()
    expected=collect(None)
    actual=collect(4)
    assert len(actual)==12
    for a,b in zip(actual,expected):
        for key in a: np.testing.assert_array_equal(a[key],b[key])


def test_cached_window_matches_native_real_samples():
    c=config.get_config("pi05_joint14_mix24_sdk_v1")
    d=c.data.create(c.assets_dirs,c.model)
    cached=data_loader.create_torch_dataset(d,50,c.model)
    native=data_loader.create_torch_dataset(dataclasses.replace(d,cache_window_columns=False),50,c.model)
    transform=data_loader.transform_dataset(cached,d)._transform
    indices=[0,int(cached.meta.episodes[0]["dataset_to_index"])-1,16646,547473,1417015]
    for index in indices:
        a=cached[index];b=native[index]
        assert a.keys()==b.keys()
        for key in a:
            if isinstance(a[key],str): assert a[key]==b[key]
            else: np.testing.assert_array_equal(np.asarray(a[key]),np.asarray(b[key]))
        a=transform(a);b=transform(b)
        for key in ["state","actions","action_loss_mask","tokenized_prompt","tokenized_prompt_mask"]:
            np.testing.assert_array_equal(a[key],b[key])
        for key in a["image"]: np.testing.assert_array_equal(a["image"][key],b["image"][key])
    assert cached._window_column_cache
    assert "_window_column_cache" not in cached.__getstate__()


def test_loader_chunk_must_divide_optimizer_batch():
    with pytest.raises(ValueError,match="positive divisor"):
        data_loader.TorchDataLoader(IndexDataset(),local_batch_size=16,loader_batch_size=3,framework="pytorch")
