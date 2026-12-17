from pathlib import Path
from dataclasses import replace
import json
import time
import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.preprocessing import StandardScaler
from vmi.config import Config
from vmi.data import FEATURES,synthetic_bars,validate_bars,prepare_partition,WindowDataset,fit_scaler,render_chart
from vmi.training import train_model
from vmi.artifacts import atomic_destination,write_json,dataset_identity
from vmi.models import VMI,objective


@pytest.fixture(scope="module")
def setup():
    raw,metadata=synthetic_bars()
    bars,_=validate_bars(raw,metadata)
    cfg=Config(stage="pilot",max_samples=24,batch_size=4,effective_batch_size=8,epochs=2)
    groups,manifest=prepare_partition(bars,["SPY","QQQ"],"2023-01-03","2023-03-31",cfg)
    return groups,manifest,cfg


def test_atomic_failure_preserves_original_and_no_temp(tmp_path):
    path=tmp_path/"fixture.json"; write_json(path,{"version":1})
    with pytest.raises(RuntimeError):
        with atomic_destination(path) as temporary:
            temporary.write_text("partial")
            raise RuntimeError("simulated interruption")
    assert json.loads(path.read_text())=={"version":1}
    assert len(list(tmp_path.iterdir()))==1


def test_fast_window_matches_independent_dataframe_transform(setup):
    groups,manifest,_=setup; ds=WindowDataset(groups,manifest)
    for index in [0,len(ds)//2,len(ds)-1]:
        row=manifest.iloc[index]; window=groups[row.group].iloc[int(row.t)-63:int(row.t)+1]
        values=window[["open","high","low","close","ema20","ema50"]].to_numpy(float)
        low,high=values.min(),values.max(); scale=max(high-low,1e-8)
        floor=low-.05*scale; scale*=1.1
        expected=window[FEATURES].to_numpy(dtype=np.float32)
        for name in ["open","high","low","close","ema20","ema50"]:
            expected[:,FEATURES.index(name)]=(window[name].to_numpy()-floor)/scale
        expected[:,4]=np.log1p(window.volume.to_numpy()); expected[:,4]/=max(float(expected[:,4].max()),1e-8)
        expected[:,7]/=100
        expected[:,-4:]/=scale
        actual,target=ds.raw(index)
        np.testing.assert_array_equal(actual,expected)
        np.testing.assert_array_equal(target,expected[:,:4])


def test_chunk_scaler_and_image_cache_exactness(setup):
    groups,manifest,_=setup; ds=WindowDataset(groups,manifest,cache_samples=2)
    previous=StandardScaler()
    for index in range(len(ds)): previous.partial_fit(ds.raw(index)[0])
    new=fit_scaler(ds,chunk_size=7)
    np.testing.assert_allclose(new.mean_,previous.mean_,atol=1e-10)
    np.testing.assert_allclose(new.scale_,previous.scale_,atol=1e-10)
    reference=np.stack([render_chart(ds.raw(0)[0],style) for style in ds.styles])
    np.testing.assert_array_equal(ds[0]["images"].numpy(),reference)
    np.testing.assert_array_equal(ds[0]["images"].numpy(),reference)
    for index in range(len(ds)): ds[index]
    assert len(ds._render_cache)==2


def test_pilot_cap_retains_synchronous_shuffling(setup):
    groups,manifest,_=setup
    ds=WindowDataset(groups,manifest,shuffled=True)
    assert np.mean(ds.pairing!=np.arange(len(ds)))==1
    assert (manifest.available_at.to_numpy()==manifest.available_at.iloc[ds.pairing].to_numpy()).all()


def test_resume_matches_uninterrupted_two_epochs(tmp_path,setup):
    groups,manifest,cfg=setup
    ds=WindowDataset(groups,manifest.iloc[:12],images=False)
    train_model("numeric_transformer",ds,ds,cfg,17,tmp_path/"reference",{"fixture":True})
    train_model("numeric_transformer",ds,ds,cfg,17,tmp_path/"interrupted",{"fixture":True},max_epochs_this_call=1)
    train_model("numeric_transformer",ds,ds,cfg,17,tmp_path/"interrupted",{"fixture":True})
    a=torch.load(tmp_path/"reference"/"last.pt",weights_only=False,map_location="cpu")
    b=torch.load(tmp_path/"interrupted"/"last.pt",weights_only=False,map_location="cpu")
    assert a["epoch"]==b["epoch"]==1
    assert all(torch.equal(a["model"][key],b["model"][key]) for key in a["model"])


@pytest.mark.parametrize("field,value",[("label_threshold",.002),("indicator_history",128),("render_styles",[2,3])])
def test_semantic_change_cannot_resume(tmp_path,setup,field,value):
    groups,manifest,cfg=setup
    ds=WindowDataset(groups,manifest.iloc[:8],images=False)
    train_model("numeric_transformer",ds,ds,cfg,17,tmp_path,{"fixture":True},max_epochs_this_call=1)
    with pytest.raises(ValueError,match="mismatch"):
        train_model("numeric_transformer",ds,ds,replace(cfg,**{field:value}),17,tmp_path,{"fixture":True})


def test_changed_labels_and_features_change_identity(setup):
    groups,manifest,_=setup; ds=WindowDataset(groups,manifest)
    relabelled=manifest.copy(); relabelled.loc[0,"y"]=(relabelled.y.iloc[0]+1)%3
    assert dataset_identity(ds)!=dataset_identity(WindowDataset(groups,relabelled))
    altered={key:value.copy() for key,value in groups.items()}
    key=next(iter(altered)); altered[key].loc[400,"ema20"]+=.1
    assert dataset_identity(ds)!=dataset_identity(WindowDataset(altered,manifest))


def test_clean_grounding_removal_not_random_reliability(setup):
    groups,manifest,_=setup
    batch=next(iter(torch.utils.data.DataLoader(WindowDataset(groups,manifest),batch_size=2)))
    model=VMI(16,ablation="no_grounding_mechanism").eval()
    first=model(batch)
    with torch.no_grad():
        for parameter in model.decoder.parameters(): parameter.add_(100)
    second=model(batch)
    assert torch.equal(first["gate"],second["gate"])
    assert torch.equal(first["logits"],second["logits"])
    objective(second,batch,"no_grounding_mechanism")[0].backward()
    assert all(p.grad is None or p.grad.abs().sum()==0 for p in model.decoder.parameters())


def test_prediction_reconciliation_rejects_wrong_labels_and_prices(setup):
    from vmi.reconciliation import reconcile_predictions
    _,manifest,_=setup
    frame=manifest.copy(); frame["p_down"]=.2;frame["p_flat"]=.3;frame["p_up"]=.5
    assert reconcile_predictions(frame,manifest)["samples"]==len(manifest)
    changed=frame.copy();changed.loc[0,"y"]=(int(changed.y.iloc[0])+1)%3
    with pytest.raises(ValueError,match="labels"): reconcile_predictions(changed,manifest)
    changed=frame.copy();changed.loc[0,"entry"]+=1
    with pytest.raises(ValueError,match="entry"): reconcile_predictions(changed,manifest)
    with pytest.raises(ValueError,match="manifest"): reconcile_predictions(frame.iloc[1:],manifest)
    changed=frame.copy(); changed.loc[0,"p_up"]=.4
    with pytest.raises(ValueError,match="sum to one"): reconcile_predictions(changed,manifest)


def test_pilot_ensemble_heldout_style_does_not_require_styled_numeric(tmp_path,setup):
    from vmi.pilot import run_pilot_matrix
    groups,manifest,cfg=setup
    small=replace(cfg,epochs=1,models=["numeric_transformer","chart_cnn","ensemble"],ablations=[],output_dir=str(tmp_path))
    # Routing fixture only; independent temporal split checks are covered separately.
    partitions={label:(groups,manifest.iloc[:8].copy()) for label in ["train","validation","calibration","policy"]}
    result=run_pilot_matrix(partitions,small,tmp_path,{"synthetic_routing_fixture":True},synthetic=True)
    assert result["status"]=="passed" and result["executed"]==3
    assert (tmp_path/"ensemble"/"validation_heldout_style"/"predictions.csv").exists()
    assert not (tmp_path/"numeric_transformer"/"validation_heldout_style").exists()
