import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from pyrualean_forecast.accounting import write_once


def test_parallel_resource_publication_is_complete_and_never_overwrites(tmp_path):
    def one(i):
        path=tmp_path/f'{i}.json';write_once(path,dict(index=i,values=list(range(500))))
        return json.loads(path.read_text())['index']
    with ThreadPoolExecutor(max_workers=8) as pool:
        assert list(pool.map(one,range(32)))==list(range(32))
    path=tmp_path/'0.json';old=path.read_bytes()
    with pytest.raises(FileExistsError):write_once(path,dict(overwrite=True))
    assert path.read_bytes()==old


def test_infra_root_defaults_to_the_original_checkout_and_accepts_only_its_frozen_copies(tmp_path, monkeypatch):
    from pyrualean_forecast import accounting
    monkeypatch.delenv('PYRUALEAN_INFRA_ROOT', raising=False)
    monkeypatch.setattr(accounting, 'INFRA_DEFAULT', str(tmp_path / 'RoboDojo-pyrualean-full'))
    (tmp_path / 'RoboDojo-pyrualean-full' / 'pyrualean_full').mkdir(parents=True)
    assert accounting.infra_root() == tmp_path / 'RoboDojo-pyrualean-full'
    copy = tmp_path / 'RoboDojo-pyrualean-full-pourdiag-20261108'; (copy / 'pyrualean_full').mkdir(parents=True)
    monkeypatch.setenv('PYRUALEAN_INFRA_ROOT', str(copy))
    assert accounting.infra_root() == copy
    monkeypatch.setenv('PYRUALEAN_INFRA_ROOT', str(tmp_path / 'elsewhere'))
    import pytest
    with pytest.raises(ValueError):
        accounting.infra_root()
