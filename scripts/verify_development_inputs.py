"""Audit development labels directly against the raw market cache before extension."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import pandas as pd
import numpy as np
from vmi.data import read_table, file_hash, validate_bars
from vmi.artifacts import frame_digest, write_json
from vmi.runner import base_data_hash
from vmi.config import Config,digest
from vmi.verification import read_json


def main():
    if not __debug__: raise RuntimeError('Assertions are required for this audit')
    run=ROOT/'outputs/workstation_study'
    dev=run/'development'
    meta=read_json(run/'provenance.json')
    identity=read_json(dev/'identity.json')
    parts=meta['input_hashes']
    if set(parts)!={f"{name}_{y}.csv" for name in Config().symbols for y in range(2018,2025)}: raise ValueError('Expected development snapshot')
    inputs=[]
    for name,sha in parts.items():
        file=run/'data_cache/alpaca_sip_15min'/name
        if file_hash(file)!=sha: raise ValueError('Data changed')
        inputs.append(read_table(file))
    bars,calendar=validate_bars(pd.concat(inputs,ignore_index=True),meta,"2018-01-01","2024-12-31")
    assert base_data_hash(bars,meta,Config().symbols)==identity["origin"]["data_hash"]
    assert not read_table(run/'coverage_by_session.csv').missing.any()
    prev=''
    for label in ['train','validation','calibration','policy']:
        manifest=read_table(dev/(label+'_manifest.csv'))
        assert frame_digest(manifest)==identity['splits'][label]
        assert prev<manifest.feature_start.min()
        prev=manifest.label_end.max()
        assert not manifest.duplicated(["symbol","timestamp"]).any()
        assert manifest.groupby("timestamp").size().eq(10).all()
        # Check entry and exit labels directly against exchange-clock offsets from observed bars.
        t=pd.to_datetime(manifest.timestamp,utc=True)
        prices=bars.set_index(['symbol','timestamp'])
        entry=prices.loc[pd.MultiIndex.from_arrays([manifest.symbol,t+pd.Timedelta(minutes=30)]),'open'].to_numpy()
        exit_=prices.loc[pd.MultiIndex.from_arrays([manifest.symbol,t+pd.Timedelta(minutes=75)]),'close'].to_numpy()
        assert np.array_equal(entry,manifest.entry) and np.array_equal(exit_,manifest.exit)
        r=np.log(exit_/entry)
        assert np.array_equal(np.where(r>.001,2,np.where(r<-.001,0,1)),manifest.y)
        print(label,len(manifest),flush=True)
    write_json(ROOT/'results/market_study/development_inputs.json',dict(identity=identity,quality=read_json(run/'data_quality.json'),
               counts=read_json(dev/'dataset_statistics.json'),source_digests_sha256=digest(parts),
               retrieved=meta["extracted_at"],dates_disjoint=True,price_and_label_check=True))



if __name__=='__main__':
    main()
