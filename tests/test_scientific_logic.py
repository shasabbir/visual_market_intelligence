import numpy as np
import pandas as pd
import pytest
import torch
from dataclasses import replace
from vmi.config import Config, digest, ABLATIONS
from vmi.data import (FEATURES, synthetic_bars, validate_bars, prepare_partition,
                      WindowDataset, render_chart, finite_ema, schedule_grid)
from vmi.models import VMI, make_model, objective
from vmi.evaluation import metrics, trading, select_policy, paired_bootstrap, holm
from vmi.training import seed_all, train_model

@pytest.fixture(scope="module")
def fixture_data():
    raw,meta=synthetic_bars(); bars,_=validate_bars(raw,meta)
    cfg=Config(max_samples=12,output_dir="outputs/tests")
    groups,manifest=prepare_partition(bars,["SPY","QQQ"],"2023-01-03","2023-03-31",cfg)
    return raw,meta,bars,groups,manifest,cfg

def test_forward_label_and_availability(fixture_data):
    _,_,_,groups,manifest,cfg=fixture_data
    for row in manifest.itertuples():
        frame=groups[row.group]; t=row.t
        assert row.log_return==pytest.approx(np.log(frame.close.iloc[t+5]/frame.open.iloc[t+2]))
        assert pd.Timestamp(row.available_at)==frame.timestamp.iloc[t]+pd.Timedelta(minutes=15)
        assert pd.Timestamp(row.available_at)<frame.timestamp.iloc[t+2]
        assert frame.session.iloc[t]==frame.session.iloc[t+5]
        assert row.y==(2 if row.log_return>.001 else 0 if row.log_return<-.001 else 1)

def test_calendar_dst_and_early_close():
    grid=schedule_grid("2023-03-10","2023-03-13")
    assert grid.groupby("session").timestamp.first().dt.hour.tolist()==[14,13]
    early=schedule_grid("2023-11-24","2023-11-24")
    assert len(early)==14
    assert early.timestamp.max().tz_convert("America/New_York").strftime("%H:%M")=="12:45"

def test_duplicate_naive_and_bad_ohlc_rejected(fixture_data):
    raw,meta,*_=fixture_data
    with pytest.raises(ValueError,match="Duplicate"): validate_bars(pd.concat([raw,raw.iloc[:1]]),meta)
    naive=raw.copy(); naive.timestamp=naive.timestamp.dt.tz_localize(None)
    with pytest.raises(ValueError,match="Naive"): validate_bars(naive,meta)
    bad=raw.copy(); bad.loc[0,"high"]=1
    with pytest.raises(ValueError,match="ordering"): validate_bars(bad,meta)

def test_finite_indicator_causality():
    x=np.arange(1000,dtype=float); y=x.copy(); y[600:]+=10000
    assert np.array_equal(finite_ema(x,20)[:600],finite_ema(y,20)[:600],equal_nan=True)
    assert np.isnan(finite_ema(x,20)[:255]).all()

def test_missing_bar_breaks_dependencies(fixture_data):
    _,_,bars,*_=fixture_data
    cfg=Config(max_samples=0)
    dropped=bars[(bars.symbol=="SPY")].iloc[500].timestamp
    damaged=bars[~((bars.symbol=="SPY")&(bars.timestamp==dropped))]
    _,manifest=prepare_partition(damaged,["SPY"],"2023-01-03","2023-03-31",cfg)
    for row in manifest.itertuples():
        assert not pd.Timestamp(row.feature_start)<=dropped<pd.Timestamp(row.label_end)

def test_partition_boundary_and_scaler_inputs(fixture_data):
    _,_,bars,*_=fixture_data
    _,manifest=prepare_partition(bars,["SPY"],"2023-02-01","2023-03-31",Config())
    assert pd.to_datetime(manifest.feature_start,utc=True).min()>=pd.Timestamp("2023-02-01",tz="UTC")
    assert pd.to_datetime(manifest.label_end,utc=True).max()<pd.Timestamp("2023-04-01",tz="UTC")

def test_render_shapes_and_determinism(fixture_data):
    _,_,_,groups,manifest,_=fixture_data; ds=WindowDataset(groups,manifest)
    numeric,target=ds.raw(0)
    assert np.array_equal(numeric[:,:4],target)
    assert render_chart(numeric).shape==(3,192,256)
    assert np.array_equal(render_chart(numeric),render_chart(numeric))
    assert not np.array_equal(render_chart(numeric,0),render_chart(numeric,1))
    assert np.isfinite(ds[0]["images"].numpy()).all()

def test_shuffling_is_synchronous_and_single_view_really_single(fixture_data):
    from vmi.runner import dataset
    _,_,bars,*_=fixture_data
    groups,manifest=prepare_partition(bars,["SPY","QQQ"],"2023-01-03","2023-03-31",Config())
    ds=WindowDataset(groups,manifest,shuffled=True)
    assert (manifest.available_at.to_numpy()==manifest.available_at.iloc[ds.pairing].to_numpy()).all()
    assert (ds.pairing!=np.arange(len(ds))).any()
    single=dataset(groups,manifest,None,Config(),"vmi_single_view")
    assert single[0]["images"].shape[0]==1

def test_minute_subsampling_rejected(fixture_data):
    raw,metadata,*_=fixture_data
    bad=raw.copy(); bad.loc[0,"timestamp"]+=pd.Timedelta(minutes=1)
    with pytest.raises(ValueError,match="Off-grid"): validate_bars(bad,metadata)

def test_grounding_image_only_and_gate_gradients(fixture_data):
    seed_all(17); _,_,_,groups,manifest,_=fixture_data
    batch=next(iter(torch.utils.data.DataLoader(WindowDataset(groups,manifest),batch_size=2)))
    model=VMI(len(FEATURES)); model.eval()
    out=model(batch); changed=dict(batch); changed["numeric"]=batch["numeric"]+100
    changed_out=model(changed)
    assert torch.equal(out["decoded"][0],changed_out["decoded"][0])
    assert out["gate"].min()>=0 and out["gate"].max()<=1
    loss,_=objective(out,batch); loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in model.decoder.parameters())
    assert torch.allclose(out["error"],sum((d-batch["target"]).abs().sum(-1) for d in out["decoded"])/8)

@pytest.mark.parametrize("name",["numeric_transformer","numeric_wide","lstm","chart_cnn","chart_vit","concat","concat_two_view","cross_attention","ieee_adaptation"])
def test_baseline_paths(name,fixture_data):
    _,_,_,groups,manifest,cfg=fixture_data
    ds=WindowDataset(groups,manifest,hog=name=="ieee_adaptation")
    batch=next(iter(torch.utils.data.DataLoader(ds,batch_size=2)))
    model=make_model(name,len(FEATURES),cfg,ds[0]["hog"].numel() if ds.hog else 0)
    loss,_=objective(model(batch),batch); loss.backward()
    assert torch.isfinite(loss)

def test_capacity_match_and_detached_decoder_gate(fixture_data):
    _,_,_,groups,manifest,cfg=fixture_data
    baseline=make_model("numeric_wide",len(FEATURES),cfg)
    full=make_model("vmi",len(FEATURES),cfg)
    reference=sum(p.numel() for p in full.parameters())
    matched=sum(p.numel() for p in baseline.parameters())
    assert abs(matched-reference)/reference<=.02
    batch=next(iter(torch.utils.data.DataLoader(WindowDataset(groups,manifest),batch_size=2)))
    out=full(batch)
    out["logits"].sum().backward()
    assert all(p.grad is None for p in full.decoder.parameters())

def test_joint_loss_removal(fixture_data):
    _,_,_,groups,manifest,_=fixture_data
    batch=next(iter(torch.utils.data.DataLoader(WindowDataset(groups,manifest),batch_size=2)))
    out=VMI(len(FEATURES),ablation="no_visual_objectives")(batch)
    full,parts=objective(out,batch)
    reduced,_=objective(out,batch,"no_visual_objectives")
    assert torch.allclose(full-reduced,.1*(parts["grounding"]+parts["consistency"]),atol=1e-6)

def test_official_event_metadata_controls(tmp_path):
    from vmi.runner import add_strata
    # Synthetic dates test routing only; they are not a real event calendar.
    frame=pd.DataFrame({"session":["2025-01-02","2025-01-03"],"volatility":[.1,.2]})
    events=pd.DataFrame({"session":["2025-01-02","2025-01-03"],"event":["FOMC","CPI"],
        "source_url":["https://www.federalreserve.gov/fixture","https://www.bls.gov/fixture"]})
    path=tmp_path/"fixture_events.csv"; events.to_csv(path,index=False)
    cfg=Config(event_path=str(path),output_dir=str(tmp_path/"output"))
    result=add_strata(frame,cfg,.15)
    assert result.fomc_session.tolist()==[True,False]
    assert result.cpi_session.tolist()==[False,True]
    assert (tmp_path/"output"/"official_events.json").exists()
    events.loc[0,"source_url"]="https://www.federalreserve.gov.example.org/fixture"
    events.to_csv(path,index=False)
    with pytest.raises(ValueError,match="official"): add_strata(frame,cfg,.15)

@pytest.mark.parametrize("ablation",ABLATIONS)
def test_ablation_paths(ablation,fixture_data):
    _,_,_,groups,manifest,_=fixture_data
    batch=next(iter(torch.utils.data.DataLoader(WindowDataset(groups,manifest),batch_size=2)))
    model=VMI(len(FEATURES),ablation=ablation); out=model(batch)
    loss,_=objective(out,batch,ablation); loss.backward(); assert torch.isfinite(loss)
    if ablation=="equal_gate":
        expected=.5*torch.exp(-(out["error"]+out["disagreement"])/.05)
        assert torch.allclose(out["gate"],expected)
    if ablation=="single_view": assert (out["disagreement"]==0).all()
    if ablation.startswith("reliability_scale_"):
        scale=.025 if ablation.endswith("0025") else .1
        ceiling=torch.exp(-(out["error"]+out["disagreement"])/scale)
        assert (out["gate"]<=ceiling+1e-7).all()

def test_stage_scoped_alpaca_plan_and_stable_base_hash(fixture_data):
    from vmi.runner import alpaca_year_plan,base_data_hash
    _,meta,bars,*_=fixture_data
    development=Config(stage="development",symbols=["SPY","QQQ"],transfer_symbols=["AAPL"])
    assert alpaca_year_plan(development)=={"SPY":list(range(2018,2025)),"QQQ":list(range(2018,2025))}
    final=replace(development,stage="final")
    assert alpaca_year_plan(final)["SPY"]==list(range(2018,2026))
    assert alpaca_year_plan(final)["AAPL"]==[2025]
    with pytest.raises(ValueError,match="disjoint"):
        alpaca_year_plan(replace(final,transfer_symbols=["SPY"]))
    first=base_data_hash(bars,meta,["SPY","QQQ"])
    extension=bars.iloc[:1].copy(); extension["timestamp"]=pd.Timestamp("2025-01-02T14:30:00Z")
    assert base_data_hash(pd.concat([bars,extension],ignore_index=True),meta,["SPY","QQQ"])==first
    changed=bars.copy(); changed.loc[0,"close"]+=1
    assert base_data_hash(changed,meta,["SPY","QQQ"])!=first

def test_metrics_costs_and_abstention():
    frame=pd.DataFrame(dict(symbol=["SPY"]*3,timestamp=["a","b","c"],session=["2025-01-02"]*3,
        bar_index=[2,6,10],p_down=[.1]*3,p_flat=[.1]*3,p_up=[.8]*3,y=[2]*3,entry=[100]*3,exit=[101]*3))
    m=metrics(frame.y,frame[["p_down","p_flat","p_up"]]); assert m["macro_f1"]==pytest.approx(1/3)
    stats,daily=trading(frame,.6,5)
    expected=(1.01*(1-.0005)/(1+.0005))**3-1
    assert stats["net_return"]==pytest.approx(expected)
    half,_=trading(frame,.6,5,universe=["SPY","QQQ"])
    assert half["net_return"]==pytest.approx((1+(1.01*(1-.0005)/(1+.0005)-1)/2)**3-1)
    frame.p_up=.4; assert select_policy(frame) is None
    assert holm([.01,.04])==pytest.approx([.02,.04])
    frame.p_up=.8; frame.exit=99
    assert trading(frame,.6,5)[0]["max_drawdown"]<0

def test_checkpoint_restore_and_mismatch(tmp_path,fixture_data):
    _,_,_,groups,manifest,cfg=fixture_data
    ds=WindowDataset(groups,manifest.iloc[:4],images=False)
    tiny=replace(cfg,epochs=1,batch_size=2,effective_batch_size=4)
    first=train_model("numeric_transformer",ds,ds,tiny,17,tmp_path,{"fixture":True})
    second=train_model("numeric_transformer",ds,ds,tiny,17,tmp_path,{"fixture":True})
    assert all(torch.equal(a,b) for a,b in zip(first.parameters(),second.parameters()))
    with pytest.raises(ValueError,match="mismatch"):
        train_model("numeric_transformer",ds,ds,replace(tiny,dropout=.2),17,tmp_path,{"fixture":True})

def test_paired_bootstrap_dependent_units():
    frames=[]
    for seed in [17,42]:
        frames.append(pd.DataFrame(dict(symbol=["SPY"]*30,timestamp=[str(i) for i in range(30)],
            session=[str(i//2) for i in range(30)],seed=seed,y=[i%3 for i in range(30)],
            p_down=.2,p_flat=.3,p_up=.5)))
    frame=pd.concat(frames)
    result=paired_bootstrap(frame,frame,repetitions=20,block=5)
    assert result["delta"]==0 and result["ci95"]==[0,0] and result["p"]==1

def test_final_requires_untampered_freeze(tmp_path):
    import json
    from vmi.runner import run
    with pytest.raises(ValueError,match="requires development"):
        run(Config(stage="final",output_dir=str(tmp_path),freeze_path=str(tmp_path/"missing.json")))
    freeze=tmp_path/"frozen.json"; freeze.write_text(json.dumps({"payload":{"source_hash":"changed"},"sha256":"invalid"}))
    with pytest.raises(ValueError,match="edited"):
        run(Config(stage="final",output_dir=str(tmp_path),freeze_path=str(freeze)))

def test_final_requires_all_historical_folds_before_data_access(tmp_path):
    import json
    from vmi.runner import run,source_hash
    payload={"source_hash":source_hash(),"historical_folds_required":[2022,2023,2024]}
    freeze=tmp_path/"development"/"frozen.json"; freeze.parent.mkdir()
    freeze.write_text(json.dumps({"payload":payload,"sha256":digest(payload)}))
    with pytest.raises(ValueError,match="historical folds"):
        run(Config(stage="final",output_dir=str(tmp_path),freeze_path=str(freeze)))

def test_selection_calibration_export_paths(tmp_path,fixture_data):
    from vmi.runner import run_selection,export_evidence
    import zipfile
    _,_,_,groups,manifest,cfg=fixture_data
    tiny=replace(cfg,models=["numeric_transformer","concat","vmi"],epochs=1,batch_size=4,effective_batch_size=4)
    partitions={key:(groups,manifest.iloc[:8].copy()) for key in ["train","validation","calibration","policy"]}
    scaler,choices,comparators=run_selection(partitions,tiny,tmp_path,{"synthetic_test_fixture":True})
    assert set(choices)==set(tiny.models)
    assert comparators==["numeric_transformer","concat"]
    assert all(value["temperature"]>0 for value in choices.values())
    with zipfile.ZipFile(export_evidence(tmp_path)) as archive:
        assert "choices.json" in archive.namelist()
        assert not any(name.endswith((".pkl",".pt")) for name in archive.namelist())
