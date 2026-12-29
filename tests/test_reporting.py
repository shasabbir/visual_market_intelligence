"""Check audit helpers on small artificial panels, without provider or training calls."""
import numpy as np
import pandas as pd
import pytest

from scripts.reconcile_study import check_final_manifest, inspect_style, PROBS
from scripts.continue_study import verify_history
from vmi.artifacts import write_json


def test_style_is_paired_by_time_and_symbol():
    f=pd.DataFrame({"symbol":["a","a","b"],"timestamp":["t1","t2","t1"]})
    f[PROBS]=np.eye(3)
    other=f.iloc[::-1].copy()
    assert inspect_style(f,other)==dict(flip_rate=0,mean_tv=0)
    other.loc[0,PROBS]=[0,.25,.75]
    result=inspect_style(f,other)
    assert result==pytest.approx({"flip_rate":1/3,"mean_tv":1/3})
    with pytest.raises(ValueError,match="Style keys"):
        inspect_style(f,other.iloc[1:])


def test_locked_manifest_labels_and_dates():
    f=pd.DataFrame(dict(symbol=["x"]*3,entry=[1.]*3,exit=np.exp([-.02,0,.02]),y=[0,1,2],
                        log_return=[-.02,0,.02],session=["2025-02-10"]*3,
                        label_end=["2025-02-10"]*3,feature_start=["2025-01-09"]*3))
    check_final_manifest(f,["x"],.001)
    with pytest.raises(ValueError,match="Missing test"):
        check_final_manifest(f,["x","y"],.001)
    with pytest.raises(ValueError,match="Bad labels"):
        check_final_manifest(f.assign(y=1),["x"],.001)
    with pytest.raises(ValueError,match="Incorrect test period"):
        check_final_manifest(f.assign(feature_start="2024-12-31"),["x"],.001)


def test_invalid_training_evidence(tmp_path):
    write_json(tmp_path/"runtime.json",dict(peak_gpu_bytes=20,environment=dict(gpu="fixture")))
    write_json(tmp_path/"history.json",[dict(finite_gradient_updates=1)])
    verify_history(tmp_path)
    write_json(tmp_path/"history.json",[dict(finite_gradient_updates=0)])
    with pytest.raises(ValueError,match="Invalid training history"):
        verify_history(tmp_path)
