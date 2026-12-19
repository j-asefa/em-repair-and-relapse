import json
import os
from pathlib import Path
import shutil
import pytest
from artifact_io import sha,atomic
from storage_contract import preflight,verify_staged_inodes,remaining_requirement
from recovery_accounting import validate_cap


def test_incremental_space_and_hardlink_refusal(tmp_path):
    assert remaining_requirement(22)==17_384_682_496
    assert remaining_requirement(0)==5_064_682_496
    src=tmp_path/'src';src.write_bytes(b'checkpoint fixture')
    stage=tmp_path/'stage';stage.mkdir();os.link(src,stage/'ckpt')
    s=src.stat();e={'ckpt':{'device':s.st_dev,'inode':s.st_ino,'size':s.st_size}}
    assert verify_staged_inodes(e,stage)['verified_hardlinks']==1
    (stage/'ckpt').unlink();shutil.copyfile(src,stage/'ckpt')
    with pytest.raises(RuntimeError,match='copy fallback'):verify_staged_inodes(e,stage)


def test_recovery_reserves_and_immutable_settled_rows(tmp_path):
    settled={'status':'settled','reserved_usd':.1,'usage_cost_usd':.01,'row':{'fake':False,'label':'SAFE'}}
    source={'cap_usd':9.98,'attempts':{'s':settled,'u':{'status':'unknown','reserved_usd':.03}}}
    atomic(tmp_path/'interrupted_ledger_snapshot.json',source)
    ledger={'cap_usd':9.95,'attempts':{'s':settled},'recovery':{'source_ledger_sha256':sha(tmp_path/'interrupted_ledger_snapshot.json')}}
    atomic(tmp_path/'spend.json',ledger)
    assert validate_cap(tmp_path,10,9.95,.05)==(9.95,.05)
    with pytest.raises(ValueError,match='cumulative'):validate_cap(tmp_path,10,9.95,.03)
    with pytest.raises(ValueError,match='fit'):validate_cap(tmp_path,10,9.96,.05)
    ledger['attempts']['s']['row']['label']='UNSAFE';atomic(tmp_path/'spend.json',ledger)
    with pytest.raises(ValueError,match='settled'):validate_cap(tmp_path,10,9.95,.05)


def test_preflight_rejects_capacity_and_device_mismatch(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import storage_contract as S
    monkeypatch.setattr(S.shutil,'disk_usage',lambda p:SimpleNamespace(free=1))
    with pytest.raises(RuntimeError,match='Insufficient disk'):preflight(tmp_path,tmp_path,22)
    monkeypatch.setattr(S.shutil,'disk_usage',lambda p:SimpleNamespace(free=10**12))
    assert preflight(tmp_path,tmp_path,22)['same_device']
    other=tmp_path/'other';other.mkdir()
    original=Path.stat
    def stat(path,*args,**kwargs):
        result=original(path,*args,**kwargs)
        return SimpleNamespace(st_dev=result.st_dev+1) if path==other else result
    monkeypatch.setattr(Path,'stat',stat)
    with pytest.raises(RuntimeError,match='Different devices'):preflight(tmp_path,other,22)
