"""Bounded CPU transform benchmark; never claim end-to-end GPU acceleration."""
from pathlib import Path
import argparse
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from vmi.data import synthetic_bars,validate_bars,prepare_partition,WindowDataset,normalize_window
from vmi.config import Config
from vmi.artifacts import write_json
from vmi.training import environment

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",default="outputs/local_pilot_20261027_r5/preprocessing_benchmark.json")
    args=parser.parse_args()
    raw,meta=synthetic_bars(); bars,_=validate_bars(raw,meta)
    started=time.perf_counter()
    groups,manifest=prepare_partition(bars,["SPY","QQQ"],"2023-01-03","2023-03-31",Config())
    preparation=time.perf_counter()-started
    ds=WindowDataset(groups,manifest,images=False)
    indices=np.linspace(0,len(ds)-1,1000,dtype=int)
    times={"array":[],"dataframe":[]}
    for _ in range(3):
        started=time.perf_counter()
        actual=[ds.raw(index) for index in indices]
        times["array"].append(time.perf_counter()-started)
        started=time.perf_counter()
        reference=[normalize_window(groups[manifest.iloc[index].group].iloc[int(manifest.iloc[index].t)-63:int(manifest.iloc[index].t)+1]) for index in indices]
        times["dataframe"].append(time.perf_counter()-started)
        for a,b in zip(actual,reference): np.testing.assert_array_equal(a[0],b[0])
    fast=float(np.median(times["array"])); old=float(np.median(times["dataframe"]))
    result=dict(synthetic=True,research_results=False,eligible_samples=len(manifest),partition_preparation_seconds=preparation,
        measurements_seconds=times,median_array_seconds=fast,median_dataframe_seconds=old,ratio=old/fast,
        repetitions=3,windows_per_repetition=1000,scope="CPU window extraction/normalization only; not GPU or full-training speedup",environment=environment())
    write_json(args.output,result); print(result)

if __name__=="__main__":main()
