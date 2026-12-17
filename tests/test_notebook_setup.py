"""Regression checks execute the delivered notebook cells, not copied setup logic."""
import importlib
import importlib.util
from pathlib import Path
import subprocess
import sys
import nbformat
import pytest


def cells():
    root=Path(__file__).resolve().parents[1]
    return [c.source for c in nbformat.read(root/"vmi_kaggle.ipynb",as_version=4).cells if c.cell_type=="code"]


def fake_dependencies(monkeypatch,missing=False):
    calls=[]
    monkeypatch.setattr(importlib.util,"find_spec",lambda module:None if missing else object())
    monkeypatch.setattr(importlib,"import_module",lambda module:object())
    monkeypatch.setattr(subprocess,"check_call",lambda command:calls.append(command))
    return calls


def test_dependency_cell_no_configuration_no_nameerror(monkeypatch):
    calls=fake_dependencies(monkeypatch,missing=True)
    namespace={}
    exec(cells()[1],namespace)
    assert namespace["INSTALL_MISSING"] is True
    assert namespace["DEPENDENCIES_READY"] is True
    assert len(calls)==1
    assert "STAGE" not in namespace  # no implicit synthetic/research switch


def test_dependency_cell_preserves_explicit_install_disable(monkeypatch):
    calls=fake_dependencies(monkeypatch,missing=True)
    namespace={"INSTALL_MISSING":False}
    with pytest.raises(RuntimeError,match="Install these dependencies first"):
        exec(cells()[1],namespace)
    assert namespace["DEPENDENCIES_READY"] is False and not calls


@pytest.mark.parametrize("index,expected",[(2,"Run cell 2"),(3,"Run cells 1-3"),
    (4,"Inputs are not ready"),(5,"Run cells 1-5"),(6,"Run cells 1-3")])
def test_out_of_order_cells_fail_actionably_not_nameerror(index,expected):
    with pytest.raises(RuntimeError,match=expected): exec(cells()[index],{})


def test_bootstrap_missing_resume_setting_and_repeat(monkeypatch,tmp_path):
    monkeypatch.chdir(tmp_path)
    # Preserve the test process's module registry; the cell deliberately refreshes vmi imports.
    saved={k:v for k,v in sys.modules.items() if k=="vmi" or k.startswith("vmi.")}
    previous_path=list(sys.path)
    try:
        namespace={"DEPENDENCIES_READY":True}
        exec(cells()[2],namespace)
        assert namespace["RESUME_DIR"]=="" and namespace["BOOTSTRAP_READY"]
        exec(cells()[2],namespace)
        assert namespace["BOOTSTRAP_READY"]
        with pytest.raises(RuntimeError,match="Run cell 1"):
            exec(cells()[3],namespace)
    finally:
        sys.path[:]=previous_path
        for name in list(sys.modules):
            if name=="vmi" or name.startswith("vmi."): sys.modules.pop(name)
        sys.modules.update(saved)


def test_resume_bootstrap_is_idempotent_same_session(monkeypatch,tmp_path):
    monkeypatch.chdir(tmp_path)
    saved={k:v for k,v in sys.modules.items() if k=="vmi" or k.startswith("vmi.")}
    previous_path=list(sys.path)
    source=tmp_path/"saved_outputs"; source.mkdir()
    (source/"fixture.json").write_text('{"synthetic":true}')
    try:
        namespace={"DEPENDENCIES_READY":True,"RESUME_DIR":str(source)}
        exec(cells()[2],namespace)
        exec(cells()[2],namespace)
        assert (namespace["OUTPUT"]/"fixture.json").is_file()
    finally:
        sys.path[:]=previous_path
        for name in list(sys.modules):
            if name=="vmi" or name.startswith("vmi."): sys.modules.pop(name)
        sys.modules.update(saved)
