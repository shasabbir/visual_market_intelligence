import pytest
from scripts import recovery_store as backup


def test_backup_preserves_versions_without_overwrite(tmp_path,monkeypatch):
    root=tmp_path/"outputs"
    monkeypatch.setattr(backup,"OUT",root)
    monkeypatch.setattr(backup,"STORE",root/"recovery")
    job=root/"workstation_study"
    job.mkdir(parents=True)
    spec=job/"spec.json"
    spec.write_text('{"epoch":1}')
    (job/".partial.json").write_text("{")
    (job/".env").write_text("dummy")
    backup.snapshot()
    first=backup.last_snapshot()
    backup.verify(first)
    assert list(first["files"])==["workstation_study/spec.json"]
    spec.write_text('{"epoch":22}')
    assert not backup.restore_missing(first)
    assert spec.read_text()=='{"epoch":22}'
    backup.snapshot()
    second=backup.last_snapshot()
    spec.unlink()
    assert len(backup.restore_missing(second))==1
    assert spec.read_text()=='{"epoch":22}'
    spec.unlink()
    assert len(backup.restore_missing(first))==1
    assert spec.read_text()=='{"epoch":1}'
    backup.blob(second["files"]["workstation_study/spec.json"]["sha"]).write_bytes(b"bad")
    with pytest.raises(ValueError,match="Damaged backup"):
        backup.verify(second)


def test_incomplete_snapshots_are_never_selected(tmp_path,monkeypatch):
    root=tmp_path/"outputs"
    monkeypatch.setattr(backup,"OUT",root)
    monkeypatch.setattr(backup,"STORE",root/"recovery")
    job=root/"workstation_study"
    job.mkdir(parents=True)
    (job/"spec.json").write_text("{}")
    backup.snapshot()
    first=backup.last_snapshot()
    (job/"last.pt").write_bytes(b"incomplete checkpoint")
    assert backup.snapshot()["errors"]
    assert backup.last_snapshot()==first
    with pytest.raises(ValueError,match="Unsafe recovery"):
        backup.restore_missing({"files":{"../unrelated.json":{}}})
