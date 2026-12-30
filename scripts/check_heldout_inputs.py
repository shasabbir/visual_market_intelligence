"""Independent calendar and outcome audit of all held-out manifests after final unlock."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from vmi.config import Config
from vmi.artifacts import write_json,frame_digest
from vmi.data import file_hash,read_table,validate_bars
from vmi.verification import read_json,require
from vmi.runner import source_hash


def audit():
    run=ROOT/"outputs/workstation_study"
    prior=read_json(run/"before_final_verification.json")
    freeze=read_json(run/"development/frozen.json")
    cfg=Config(**freeze["payload"]["config"])
    require(prior["source_hash"]==source_hash() and prior["freeze"]==freeze["sha256"] and
            all(set(prior["folds"][str(year)])==set(cfg.models) for year in (2022,2023,2024)),
            "Historical verification absent")
    meta=read_json(run/"provenance.json")
    report={}
    for year in [2022,2023,2024,2025]:
        sets=[("test",cfg.symbols)]
        if year==2025: sets.append(("transfer",cfg.transfer_symbols))
        for split,universe in sets:
            folder=run/"final" if year==2025 else run/"historical"/str(year)
            f=read_table(folder/(split+"_manifest.csv"))
            series=[]
            for symbol in universe:
                name=f"{symbol}_{year}.csv"
                path=run/"data_cache/alpaca_sip_15min"/name
                require(file_hash(path)==meta["input_hashes"][name],"Bar identity changed")
                series.append(read_table(path))
            bars,grid=validate_bars(pd.concat(series,ignore_index=True),meta,str(year)+"-01-01",str(year)+"-12-31")
            require(len(bars)==len(grid)*len(universe),"Unexpected incomplete coverage")
            # Reconstruct all eligible times independently from the exchange schedule.
            slots=grid[grid.session.eq(grid.session.shift(-5)) & (grid.index>=318)]
            expected=pd.MultiIndex.from_product([sorted(universe),slots.timestamp])
            observed=pd.MultiIndex.from_arrays([f.symbol,pd.to_datetime(f.timestamp,utc=True)])
            require(observed.is_unique and expected.equals(observed.sort_values()),"Incorrect eligible window set")
            issue=pd.to_datetime(f.timestamp,utc=True)
            require((issue+pd.Timedelta(minutes=15)).equals(pd.to_datetime(f.available_at,utc=True)),
                    "Availability time mismatch")
            prices=bars.set_index(["symbol","timestamp"])
            def at(minutes,col):
                return prices.loc[pd.MultiIndex.from_arrays([f.symbol,issue+pd.Timedelta(minutes=minutes)]),col].to_numpy()
            entry,exit_=at(30,"open"),at(75,"close")
            require(np.array_equal(entry,f.entry) and np.array_equal(exit_,f.exit),"Trade price mismatch")
            ret=np.log(exit_/entry)
            require(np.array_equal(np.where(ret>.001,2,np.where(ret<-.001,0,1)),f.y),"Outcome mismatch")
            key=f"{year}_{split}"
            report[key]=dict(samples=len(f),origins=issue.nunique(),sessions=f.session.nunique(),
                             bars=len(bars),classes=f.y.value_counts().to_dict(),manifest=frame_digest(f))
            print(key,report[key],flush=True)
    write_json(ROOT/"results/market_study/heldout_inputs.json",report)


if __name__=="__main__":
    audit()
