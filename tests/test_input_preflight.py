import json
from pathlib import Path
import nbformat
import pandas as pd
import pytest
from vmi.config import Config,digest
from vmi.data import resolve_upload_files,load_uploaded
from vmi.preflight import discover_inputs,check_inputs


@pytest.fixture
def uploaded(tmp_path):
    # One synthetic row checks header/path routing, never the scientific coverage requirement.
    frame=pd.DataFrame([dict(symbol="SPY",timestamp="2023-01-03T14:30:00Z",open=100,high=101,low=99,close=100,volume=10)])
    path=tmp_path/"fixture.csv"; frame.to_csv(path,index=False)
    meta=tmp_path/"metadata.json"
    meta.write_text(json.dumps(dict(provider="synthetic",synthetic=True,feed="sip",timeframe="15Min",adjustment="raw",
        extracted_at="2026-10-11T00:00:00Z",license="synthetic fixture only",timestamp_convention="bar_start_utc")))
    return frame,path,meta


def test_smoke_needs_no_upload_or_remote_credentials(tmp_path):
    report=check_inputs(Config(),input_root=tmp_path)
    assert report["ready"] and report["source"]=="synthetic fixture only"


@pytest.mark.parametrize("path",["","missing.csv"])
def test_missing_data_stops_with_available_paths(path,uploaded,tmp_path):
    _,candidate,meta=uploaded
    with pytest.raises(FileNotFoundError,match="No research run has started") as failure:
        check_inputs(Config(stage="pilot",data_path=path,metadata_path=str(meta)),input_root=tmp_path)
    assert str(candidate) in str(failure.value)
    assert "DATA_PATH" in str(failure.value)


def test_blank_path_does_not_read_current_directory(monkeypatch,tmp_path):
    monkeypatch.chdir(tmp_path)
    (tmp_path/"unrelated.csv").write_text("not,the,required,data")
    with pytest.raises(FileNotFoundError,match="DATA_PATH is empty"): resolve_upload_files("")


@pytest.mark.parametrize("route",["csv","parquet","directory"])
def test_header_and_provenance_preflight(route,uploaded,tmp_path):
    frame,path,meta=uploaded
    if route=="parquet":
        path=tmp_path/"fixture.PARQUET"; frame.to_parquet(path,index=False)
    elif route=="directory": path=tmp_path
    cfg=Config(stage="pilot",data_path=str(path),metadata_path=str(meta))
    report=check_inputs(cfg,input_root=tmp_path)
    assert report["ready"] and report["files"]==1
    loaded,_=load_uploaded(str(path),str(meta))
    assert len(loaded)==1


def test_missing_metadata_and_unsupported_feed(uploaded,tmp_path):
    _,path,meta=uploaded
    with pytest.raises(FileNotFoundError,match="METADATA_PATH is empty"):
        check_inputs(Config(stage="pilot",data_path=str(path)),input_root=tmp_path)
    facts=json.loads(meta.read_text()); facts["feed"]="iex"; meta.write_text(json.dumps(facts))
    with pytest.raises(ValueError,match="requires SIP"):
        check_inputs(Config(stage="pilot",data_path=str(path),metadata_path=str(meta)),input_root=tmp_path)


def test_missing_columns_and_bounded_discovery(uploaded,tmp_path):
    _,path,meta=uploaded; path.write_text("timestamp,close\na,100\n")
    assert len(discover_inputs(tmp_path,limit=1))==1
    with pytest.raises(ValueError,match="missing bar columns"):
        check_inputs(Config(stage="pilot",data_path=str(path),metadata_path=str(meta)),input_root=tmp_path)


def test_alpaca_is_explicit_and_remote_access_unverified(tmp_path):
    cfg=Config(stage="pilot",data_source="alpaca")
    with pytest.raises(ValueError,match="ALPACA_LICENSE_NOTE"): check_inputs(cfg,input_root=tmp_path)
    report=check_inputs(cfg,license_note="fixture: authorized access not actually checked",input_root=tmp_path)
    assert report["remote_access"].startswith("not verified")


def test_fold_and_final_require_explicit_settings(tmp_path):
    with pytest.raises(ValueError,match="STAGE='development'"): check_inputs(Config(),2022,input_root=tmp_path)
    with pytest.raises(FileNotFoundError,match="FREEZE_PATH"):
        check_inputs(Config(stage="final"),input_root=tmp_path)


def test_notebook_execution_refuses_missing_or_stale_preflight(tmp_path):
    root=Path(__file__).resolve().parents[1]
    notebook=nbformat.read(root/"vmi_kaggle.ipynb",as_version=4)
    execution=next(c.source for c in notebook.cells if c.cell_type=="code" and 'result = (run_historical_fold' in c.source)
    def forbidden(*args): raise AssertionError("Training must not be called")
    namespace=dict(INPUT_READY=False,run=forbidden)
    with pytest.raises(RuntimeError,match="Inputs are not ready"): exec(execution,namespace)
    namespace.update(INPUT_READY=True,INPUT_SIGNATURE="previous",current_input_signature=lambda:"changed")
    with pytest.raises(RuntimeError,match="Settings changed"): exec(execution,namespace)
