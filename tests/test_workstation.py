"""Regression checks for local acceleration, intervention and evidence verification."""
from dataclasses import replace
import json
import numpy as np
import pandas as pd
import pytest
import torch
from scipy.special import softmax
from sklearn.metrics import f1_score
from vmi.artifacts import frame_digest, write_json
from vmi.batches import WindowBatches
from vmi.config import Config
from vmi.data import WindowDataset, fit_scaler, prepare_partition, synthetic_bars, validate_bars
from vmi.evaluation import paired_bootstrap
from vmi.mechanism import paired_diagnostics
from vmi.models import VMI
from vmi.runner import save_evaluation
from vmi.verification import check_predictions, read_table


@pytest.fixture(scope="module")
def fixture():
    data, meta=synthetic_bars()
    bars,_=validate_bars(data,meta)
    return prepare_partition(bars,["SPY","QQQ"],"2023-01-03","2023-03-31",Config(max_samples=24))


@pytest.mark.parametrize("styles,hog,shuffled", [([0,1],False,True),([2,3],False,False),([0],True,False)])
def test_indexed_cache_matches_direct_samples(tmp_path,fixture,styles,hog,shuffled):
    ds=WindowDataset(*fixture,fit_scaler(WindowDataset(*fixture)),styles,shuffled,hog=hog)
    cfg=Config(output_dir=str(tmp_path), batch_size=7)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    expected=list(torch.utils.data.DataLoader(ds,batch_size=7,shuffle=True))
    torch.manual_seed(42)
    actual=list(WindowBatches(ds,cfg,True,device))
    assert len(actual)==len(expected)==4
    for x,y in zip(expected,actual):
        assert x.keys()==y.keys()
        for key in x:
            assert torch.equal(x[key],y[key].cpu()), key
    file=next(tmp_path.rglob("raw.npy"))
    with file.open("ab") as stream:
        stream.write(b"bad")
    with pytest.raises(ValueError,match="cache hash"):
        next(iter(WindowBatches(ds,cfg,False,device)))


def test_gate_intervention_same_classifier(fixture):
    ds=WindowDataset(*fixture)
    model=VMI(16).eval()
    batch=next(iter(torch.utils.data.DataLoader(ds,batch_size=4)))
    with torch.no_grad():
        out=model(batch,intervention=True)
        assert "gate_off_logits" not in model(batch)
        torch.testing.assert_close(out["gate_off_logits"],model.head(model.temporal(batch["numeric"]).mean(1)))
        assert not torch.equal(out["gate_off_logits"],out["numeric_logits"])
    df=ds.manifest.iloc[:4].copy()
    df["gate_mean"]=[0,.01,.05,.15]
    for i, label in enumerate(["down","flat","up"]):
        df["gate_off_logit_"+label]=out["gate_off_logits"][:,i].numpy()
        df["p_"+label]=softmax(out["logits"].numpy(),axis=1)[:,i]
    rows=paired_diagnostics(df,{"copy":df.iloc[::-1]})["groups"]
    assert [r["n"] for r in rows]==[4,1,1,1,1]
    assert rows[0]["scores"]["vmi"]==rows[0]["scores"]["copy"]


def test_actual_fold_check_rejects_invalid_metrics(tmp_path,fixture):
    _,manifest=fixture
    manifest.to_csv(tmp_path/"manifest.csv",index=False)
    read=read_table(tmp_path/"manifest.csv")
    assert frame_digest(read)==frame_digest(manifest)
    frame=read.copy()
    frame["p_down"]=.1
    frame["p_flat"]=.2
    frame["p_up"]=.7
    cfg=Config(symbols=["SPY","QQQ"])
    _,report=save_evaluation(frame,tmp_path,cfg,.5,.01,17)
    args=tmp_path,read,17,{"threshold":.5},cfg,cfg.symbols
    assert check_predictions(*args)["samples"]==len(read)
    report["macro_f1"]+=.1
    write_json(tmp_path/"metrics.json",report)
    with pytest.raises(ValueError,match="macro_f1"):
        check_predictions(*args)


def test_block_bootstrap_same_as_repeated_rows():
    rng=np.random.default_rng(7)
    frames=[]
    for _ in range(2):
        f=pd.DataFrame([(s,d,x,(s+d+x)%3) for s in (17,42) for d in range(12)
                        for x in range(1+d%3)],columns=["seed","session","symbol","y"])
        f["timestamp"]=f.session
        f[["p_down","p_flat","p_up"]]=rng.dirichlet([1,1,1],len(f))
        frames.append(f)
    result=paired_bootstrap(*frames,repetitions=31,block=3)
    def delta(days):
        indices=np.concatenate([np.where(frames[0].session==d)[0] for d in days])
        values=[]
        for f in frames:
            scores=[]
            for _,part in f.iloc[indices].groupby("seed"):
                scores.append(f1_score(part.y,part[["p_down","p_flat","p_up"]].to_numpy().argmax(1),
                                       average="macro",labels=[0,1,2],zero_division=0))
            values.append(np.mean(scores))
        return values[0]-values[1]
    rng=np.random.default_rng(17)
    draws=[delta([i for start in rng.integers(0,10,size=4) for i in range(start,start+3)]) for _ in range(31)]
    assert result["delta"]==pytest.approx(delta(range(12)))
    np.testing.assert_allclose(result["ci95"],np.quantile(draws,[.025,.975]))


def test_all_folds_are_recomputed_before_access(tmp_path,fixture,monkeypatch):
    """Mock the artifact layout in pytest's scratch space, never call a data provider."""
    from vmi import runner
    from vmi.config import digest
    from vmi.data import file_hash
    from vmi.verification import verify_before_final
    cfg=Config(stage="development",output_dir=str(tmp_path))
    origin=dict(source_hash="fixture",data_hash="fixture",synthetic=False)
    choices={m:dict(score=.3,temperature=1.,threshold=None,path=m,learning_rate=.0001,dropout=.1)
             for m in cfg.models}
    selection=dict(choices=choices,comparators=["numeric_transformer","concat"])
    dev=tmp_path/"development"
    def make_selection(folder,identity):
        write_json(folder/"identity.json",identity)
        write_json(folder/"choices.json",selection)
        files=["choices.json","identity.json"]
        for m in cfg.models:
            if m=="ensemble": continue
            write_json(folder/m/"spec.json",dict(identity=identity,model=m,seed=17,learning_rate=.0001,dropout=.1))
            weight=m+("/model.json" if m=="xgboost" else "/best.pt")
            (folder/weight).write_bytes(b"fixture")
            files.extend([m+"/spec.json",weight])
        return files
    files=make_selection(dev,dict(origin=origin,scientific_config=cfg.scientific_dict()))
    (dev/"scaler.pkl").write_bytes(b"fixture")
    write_json(dev/"mechanism.json",{"scope":"fixture"})
    payload=dict(identity=origin,source_hash="fixture",config=cfg.dict(),historical_folds_required=[2022,2023,2024],
                 final_test_year=2025,scaler_sha256=file_hash(dev/"scaler.pkl"),**selection,
                 selected_hashes={f:file_hash(dev/f) for f in files+["mechanism.json"]})
    frozen=dev/"frozen.json"
    write_json(frozen,dict(payload=payload,sha256=digest(payload)))
    for yr in payload["historical_folds_required"]:
        folder=tmp_path/"historical"/str(yr)
        frame=fixture[1].iloc[:len(cfg.symbols)].copy()
        frame["symbol"]=cfg.symbols
        for col in ["session","timestamp","available_at","label_end","feature_start"]:
            frame[col]=frame[col].str.replace("2023-",str(yr)+"-",regex=False)
        make_selection(folder,dict(origin=dict(origin,test_year=yr),scientific_config=cfg.scientific_dict(),
                                   splits={"test":frame_digest(frame)}))
        frame.to_csv(folder/"test_manifest.csv",index=False)
        predictions=runner.probabilities(frame,np.random.default_rng(yr).normal(size=(len(frame),3)).astype("float32"))
        for m in choices:
            runner.save_evaluation(predictions,folder/m/"test",cfg,None,.01,17)
    audit=verify_before_final(tmp_path,"fixture")
    assert sum(map(len,audit["folds"].values()))==36
    monkeypatch.setattr(runner,"source_hash",lambda: "fixture")
    monkeypatch.setattr(runner,"obtain_data",lambda *args:pytest.fail("must not request any market data"))
    request=replace(cfg,stage="final",freeze_path=str(frozen))
    job=folder/"vmi"/"test"
    report=json.loads((job/"metrics.json").read_text())
    report["mcc"]+=.1
    write_json(job/"metrics.json",report)
    with pytest.raises(ValueError,match="mcc"):
        runner.run(request)
    (job/"predictions.csv").unlink()
    with pytest.raises(FileNotFoundError,match="predictions.csv"):
        runner.run(request)
