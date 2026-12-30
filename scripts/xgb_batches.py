"""Workstation adapter for the row-independent StandardScaler transform only.

The unchanged base runner is versioned separately. Bind the adapter to a
saved equivalence report and reject any numerical differences at run time.
"""
from pathlib import Path
import json
import numpy as np
from vmi import runner
from vmi.data import FEATURES, file_hash
from vmi.verification import require


def flat_features(dataset):
    width=len(FEATURES)
    scaler=dataset.scaler
    result=np.empty((len(dataset),64*width),dtype=np.float32)
    for start in range(0,len(dataset),512):
        stop=min(start+512,len(dataset))
        rows=np.stack([dataset.raw(i)[0] for i in range(start,stop)]).reshape(-1,width)
        transformed=scaler.transform(rows)
        # Recompute the same two float32 in-place operations independently.
        rows-=scaler.mean_.astype(rows.dtype)
        rows/=scaler.scale_.astype(rows.dtype)
        require(np.array_equal(rows.view("u4"),transformed.view("u4")),"Scaling mismatch")
        result[start:stop]=transformed.reshape(stop-start,-1)
    return result


def enable(report):
    evidence=json.loads(Path(report).read_text(encoding="utf8"))
    require(evidence["base"]==runner.source_hash() and evidence["adapter"]==file_hash(__file__)
            and evidence["identical"] is True,"Missing or stale XGBoost preprocessing verification")
    runner.flat_features=flat_features
    print("XGBoost StandardScaler batch adapter",evidence["adapter"])
