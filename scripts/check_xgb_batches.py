"""Replay the 2022 predictions with the proposed StandardScaler batching adapter."""
import sys
import pickle
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import xgb_batches
from vmi import runner
from vmi.data import read_table,validate_bars,file_hash,prepare_partition
from vmi.artifacts import frame_digest,write_json
from vmi.verification import PROBS,read_json,require
import pandas as pd
import numpy as np
from xgboost import XGBClassifier


def main():
    run=ROOT/"outputs/workstation_study"
    folder=run/"historical/2022"
    source=read_json(run/"provenance.json")
    frames=[]
    for name,sha in source["input_hashes"].items():
        if int(name[-8:-4])!=2022: continue
        path=run/"data_cache/alpaca_sip_15min"/name
        require(sha==file_hash(path),"2022 data changed")
        frames.append(read_table(path))
    bars,_=validate_bars(pd.concat(frames,ignore_index=True),source,"2022-01-01","2022-12-31")
    cfg=runner.Config(stage="development")
    partition=prepare_partition(bars,cfg.symbols,"2022-01-01","2022-12-31",cfg)
    require(frame_digest(partition[1])==read_json(folder/"identity.json")["splits"]["test"],"Manifest mismatch")
    with (folder/"scaler.pkl").open("rb") as stream:
        scaler=pickle.load(stream)
    ds=runner.dataset(*partition,scaler,cfg,"xgboost")
    new=xgb_batches.flat_features(ds)
    model=XGBClassifier()
    model.load_model(folder/"xgboost/model.json")
    logits=np.log(model.predict_proba(new).clip(1e-12,1))
    temp=read_json(folder/"choices.json")["choices"]["xgboost"]["temperature"]
    probs=runner.probabilities(ds.manifest,logits,temp)
    original=read_table(folder/"xgboost/test/predictions.csv")
    require(probs[["symbol","timestamp"]].equals(original[["symbol","timestamp"]]),"Wrong order")
    require(np.array_equal(probs[PROBS].values,original[PROBS].values),"Prediction difference")
    print("All 2022 probabilities matched",flush=True)
    reference=runner.flat_features(ds)
    require(np.array_equal(reference.view("u4"),new.view("u4")),"Feature difference")
    report=dict(base=runner.source_hash(),adapter=file_hash(xgb_batches.__file__),
                examples=len(ds),features=new.size,probabilities=3*len(ds),identical=True)
    write_json(ROOT/"results/market_study/xgb_equivalence.json",report)
    print(report)


if __name__=="__main__":
    main()
