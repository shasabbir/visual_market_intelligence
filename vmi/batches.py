"""Reuse deterministic window transforms and lossless palette indices on local disk.

No labels or split-dependent standardization enter the cache. Training retains the
DataLoader sampler and each access applies the requested numerical scaler and pairing.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os
import json
import numpy as np
import torch
from torch.utils.data import DataLoader
from PIL import ImageColor, __version__ as pillow_version
from .artifacts import atomic_destination, frame_digest, write_json
from .data import PALETTES, file_hash, render_chart, FEATURES
from .config import digest


def palette(style):
    return np.asarray([ImageColor.getrgb(c) for c in PALETTES[style]],np.float32)/255


def _render_slice(args):
    source, destination, start, stop, style, hog = args
    windows = np.load(source,mmap_mode="r")
    target = np.load(destination,mmap_mode="r+")
    if hog:
        from skimage.feature import hog as extract
    for i in range(start,stop):
        if hog:
            gray=render_chart(windows[i],style).mean(axis=0)
            target[i]=extract(gray,orientations=9,pixels_per_cell=(16,16),cells_per_block=(2,2))
        else:
            target[i]=render_chart(windows[i],style,indexed=True)
    del target


# Check each reused cache once per process and again if size or mtime changes.
_verified = {}


def checked_array(path, dtype, shape, create):
    meta=path.with_suffix(".json")
    if not (path.exists() and meta.exists()):
        with atomic_destination(path) as tmp:
            a=np.lib.format.open_memmap(tmp,mode="w+",dtype=dtype,shape=shape)
            del a
            create(tmp)
        write_json(meta,{"sha256":file_hash(path)})
    fingerprint=(path.stat().st_mtime_ns,path.stat().st_size,meta.stat().st_mtime_ns)
    if _verified.get(path)!=fingerprint:
        if file_hash(path)!=json.loads(meta.read_text())["sha256"]:
            raise ValueError(f"Preprocessing cache hash mismatch: {path.name}")
        _verified[path]=fingerprint
    a=np.load(path,mmap_mode="r")
    if a.shape!=shape or a.dtype!=dtype:
        raise ValueError(f"Preprocessing cache mismatch: {path.name}")
    return a


def prepared(ds, root):
    import skimage
    key=digest([ds.feature_hash,frame_digest(ds.manifest[["group","t"]]),
                file_hash(Path(__file__)),file_hash(Path(__file__).with_name("data.py")),
                np.__version__,pillow_version,skimage.__version__])
    folder=Path(root)/"data_cache"/"windows"/key
    folder.mkdir(parents=True,exist_ok=True)
    raw=folder/"raw.npy"
    n=len(ds)

    def normalize(tmp):
        windows=np.load(tmp,mmap_mode="r+")
        for i in range(n):
            windows[i]=ds.raw(i)[0]
        del windows

    def charts(style, hog=False):
        def build(tmp):
            args=[(raw,tmp,i,min(i+512,n),style,hog) for i in range(0,n,512)]
            if len(args)==1:
                _render_slice(args[0])
            else:
                # Pool exists only during offline cache creation, never during training.
                with ProcessPoolExecutor(max_workers=min(6,len(args),os.cpu_count() or 1)) as pool:
                    for _ in pool.map(_render_slice,args):
                        pass
        path=folder/f"{'hog' if hog else 'chart'}-{style}.npy"
        return checked_array(path,np.float32 if hog else np.uint8,
                             (n,11*15*4*9) if hog else (n,192,256),build)

    features=checked_array(raw,np.float32,(n,64,len(FEATURES)),normalize)
    images=[charts(style) for style in ds.styles] if ds.images else []
    hog=charts(ds.styles[0],True) if ds.hog else None
    return features, images, hog


class WindowBatches:
    def __init__(self, dataset, cfg, shuffle, device):
        self.dataset=dataset
        self.device=device
        self.cfg=cfg
        self.shuffle=shuffle
        self.arrays=None

    def __iter__(self):
        ds=self.dataset
        if self.arrays is None:
            self.arrays=prepared(ds,self.cfg.output_dir)
        raw, images, hog=self.arrays
        colors=[torch.as_tensor(palette(s),device=self.device) for s in ds.styles] if images else []
        loader=DataLoader(range(len(ds)),batch_size=self.cfg.batch_size,shuffle=self.shuffle,num_workers=0)
        for idx in loader:
            indices=idx.numpy()
            paired=ds.pairing[indices]
            window=raw[indices]
            numeric=window.copy()
            if ds.scaler is not None:
                numeric=ds.scaler.transform(numeric.reshape(-1,len(FEATURES)),copy=False).reshape(window.shape)
            batch=dict(numeric=torch.from_numpy(numeric),target=torch.from_numpy(window[:,:,:4].copy()),
                       regime=torch.from_numpy(window[:,-1,10:12].copy()),y=torch.from_numpy(ds._labels[indices]),index=idx)
            if images:
                rgb=[table[torch.from_numpy(view[paired]).to(device=self.device,dtype=torch.long)]
                     for view,table in zip(images,colors)]
                batch["images"]=torch.stack(rgb,dim=1).permute(0,1,4,2,3).contiguous()
            if hog is not None:
                batch["hog"]=torch.from_numpy(hog[paired])
            yield batch


def batches(dataset,cfg,shuffle,device):
    if device.type=="cuda" and cfg.num_workers==0 and cfg.stage in ("pilot","development","final"):
        return WindowBatches(dataset,cfg,shuffle,device)
    return DataLoader(dataset,batch_size=cfg.batch_size,shuffle=shuffle,num_workers=cfg.num_workers)
