"""Atomic local artifacts and explicit experiment identities."""
from pathlib import Path
from contextlib import contextmanager
import os
import tempfile
import json
import hashlib
import pandas as pd
from .config import digest


@contextmanager
def atomic_destination(path):
    """Commit by same-directory replace; a failed write preserves the previous file."""
    target=Path(path); target.parent.mkdir(parents=True,exist_ok=True)
    descriptor,temporary=tempfile.mkstemp(prefix=f".{target.stem}-",suffix=target.suffix,dir=target.parent)
    os.close(descriptor)
    temporary=Path(temporary)
    try:
        yield temporary
        os.replace(temporary,target)
    finally:
        if temporary.exists(): temporary.unlink()


def write_json(path,value):
    content=json.dumps(value,indent=2,default=str,allow_nan=False)
    with atomic_destination(path) as temporary: temporary.write_text(content,encoding="utf-8")


def frame_digest(frame):
    h=hashlib.sha256()
    h.update(json.dumps(list(frame.columns)).encode())
    h.update(pd.util.hash_pandas_object(frame,index=False).to_numpy().tobytes())
    return h.hexdigest()


def dataset_identity(dataset):
    return dict(manifest=frame_digest(dataset.manifest),features=dataset.feature_hash,
        styles=list(dataset.styles) if dataset.images else [],images=dataset.images,hog=dataset.hog,
        shuffled=dataset.shuffled,pairing=digest(dataset.pairing.tolist()),
        scaler=None if dataset.scaler is None else digest(dict(
            mean=dataset.scaler.mean_.tolist(),scale=dataset.scaler.scale_.tolist(),
            observations=int(dataset.scaler.n_samples_seen_))))
