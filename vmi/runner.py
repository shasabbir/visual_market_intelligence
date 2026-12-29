"""Staged experiments. Final data are unreachable without a verified development freeze."""
from pathlib import Path
from dataclasses import replace
import json
import pickle
import shutil
import time
import traceback
import zipfile
import numpy as np
import pandas as pd
import torch
from scipy.special import softmax
from .config import Config, ETF, STOCKS, MODEL_NAMES, ABLATIONS, digest
from .data import (FEATURES, WindowDataset, validate_bars, load_uploaded, alpaca_download,
                   prepare_partition, fit_scaler, synthetic_bars, file_hash)
from .training import train_model, predict, environment, write_json, benchmark
from .evaluation import metrics, calibrate, trading, select_policy, paired_bootstrap, holm, risk_coverage
from .artifacts import atomic_destination,dataset_identity,frame_digest

NUMERIC=["numeric_transformer","numeric_wide","lstm","xgboost"]
CONVENTIONAL=["concat","concat_two_view","cross_attention","ensemble","ieee_adaptation"]

def alpaca_year_plan(cfg):
    """Explicit data boundary for remote acquisition; the final year stays unopened in development."""
    if cfg.stage=="final":
        overlap=set(cfg.symbols)&set(cfg.transfer_symbols)
        if overlap: raise ValueError(f"Primary and transfer universes must be disjoint: {sorted(overlap)}")
        return {**{symbol:list(range(2018,2026)) for symbol in cfg.symbols},
                **{symbol:[2025] for symbol in cfg.transfer_symbols}}
    return {symbol:list(range(2018,2025)) for symbol in cfg.symbols}

def base_data_hash(bars,meta,symbols):
    """Hash the frozen 2018--2024 primary history, independent of final-year extension."""
    local_year=bars.timestamp.dt.tz_convert("America/New_York").dt.year
    columns=["symbol","timestamp","open","high","low","close","volume"]
    base=bars[bars.symbol.isin(symbols)&(local_year<=2024)][columns].sort_values(["symbol","timestamp"]).reset_index(drop=True)
    if base.empty: raise ValueError("Cannot freeze an empty 2018--2024 primary history")
    source={key:meta.get(key) for key in ["provider","feed","timeframe","adjustment","timestamp_convention","asof"]}
    return digest(dict(source=source,rows=len(base),bars=frame_digest(base)))

def source_hash():
    return digest({p.name:file_hash(p) for p in sorted(Path(__file__).parent.glob("*.py"))})

def dataset(groups,manifest,scaler,cfg,name,styles=None):
    chosen=list(styles or cfg.render_styles)
    if name=="vmi_single_view" or name in ["chart_cnn","chart_vit","concat","cross_attention","ieee_adaptation"]:
        chosen=chosen[:1]
    return WindowDataset(groups,manifest,scaler,chosen,
        shuffled=name=="vmi_shuffled",images=name not in NUMERIC,hog=name=="ieee_adaptation",cache_samples=cfg.render_cache_samples)

def flat_features(ds):
    # Identical numerical information, including explicit morphology.
    values=np.empty((len(ds),64*len(FEATURES)),dtype=np.float32)
    for index in range(len(ds)): values[index]=ds.scaler.transform(ds.raw(index)[0]).reshape(-1)
    return values

def probabilities(frame,logits,temperature=1):
    result=frame.copy(); prob=softmax(np.asarray(logits,dtype=float)/temperature,axis=1)
    for k,name in enumerate(["down","flat","up"]): result[f"p_{name}"]=prob[:,k]
    return result

def obtain_data(cfg,credentials=None,license_note=""):
    if cfg.data_source=="upload": frame,meta=load_uploaded(cfg.data_path,cfg.metadata_path)
    elif cfg.data_source=="alpaca":
        if not credentials: raise ValueError("Supply Alpaca credentials through the local .env or secret store")
        frame,meta=alpaca_download(alpaca_year_plan(cfg),Path(cfg.output_dir)/"data_cache",*credentials,license_note)
    else: raise ValueError("Use upload or alpaca")
    if meta.get("synthetic"): raise ValueError("Synthetic data prohibited for research runs")
    required_symbols=cfg.symbols if cfg.stage!="final" else cfg.symbols+cfg.transfer_symbols
    frame=frame[frame.symbol.astype(str).str.upper().isin(required_symbols)].copy()
    # Development/pilot exclude final-year values before scientific validation or feature construction.
    end_year=2025 if cfg.stage=="final" else 2024
    timestamps=pd.to_datetime(frame.timestamp,utc=True)
    frame=frame[(timestamps>=pd.Timestamp("2018-01-01",tz="UTC"))&(timestamps<pd.Timestamp(f"{end_year+1}-01-01",tz="UTC"))]
    raw_count=len(frame); bars,grid=validate_bars(frame,meta,"2018-01-01",f"{end_year}-12-31")
    years=bars.timestamp.dt.tz_convert("America/New_York").dt.year
    coverage=bars.assign(year=years).groupby(["symbol","year"]).size().unstack(fill_value=0)
    required_years=list(range(2018,2025)) if cfg.stage!="final" else list(range(2018,2026))
    for symbol in required_symbols:
        symbol_years=required_years if symbol in cfg.symbols else [2025]
        if symbol not in coverage.index or any(coverage.loc[symbol].get(year,0)==0 for year in symbol_years):
            raise ValueError(f"Missing required historical coverage: {symbol}")
    folder=Path(cfg.output_dir); folder.mkdir(parents=True,exist_ok=True)
    coverage.to_csv(folder/"coverage.csv")
    write_json(folder/"provenance.json",meta)
    expected=sum(len(grid) if symbol in cfg.symbols else int(grid.session.str.startswith("2025").sum()) for symbol in required_symbols)
    observed=bars[bars.symbol.isin(required_symbols)].groupby(["symbol","session"]).size().rename("observed")
    sessions=grid.groupby("session").size().rename("expected")
    quality=[]
    for symbol in required_symbols:
        expected_sessions=sessions if symbol in cfg.symbols else sessions[sessions.index.str.startswith("2025")]
        actual=observed.loc[symbol] if symbol in observed.index.get_level_values(0) else pd.Series(dtype=int)
        table=expected_sessions.to_frame(); table["observed"]=actual.reindex(table.index,fill_value=0)
        table["missing"]=table.expected-table.observed; table["symbol"]=symbol; quality.append(table.reset_index())
    pd.concat(quality,ignore_index=True).to_csv(folder/"coverage_by_session.csv",index=False)
    write_json(folder/"data_quality.json",dict(raw_rows=raw_count,regular_session_rows=len(bars),
        off_session_rows_excluded=raw_count-len(bars),expected_calendar_slots=expected,
        note="Missing expected slots split sample dependencies; fixed surviving instrument universe limits generalization"))
    return bars,meta

def parts(bars,cfg,selection_year=2024,test_year=None):
    ranges=dict(train=("2018-01-01",f"{selection_year-1}-12-31"),
        validation=(f"{selection_year}-01-01",f"{selection_year}-04-30"),
        calibration=(f"{selection_year}-05-01",f"{selection_year}-08-31"),
        policy=(f"{selection_year}-09-01",f"{selection_year}-12-31"))
    if test_year: ranges["test"]=(f"{test_year}-01-01",f"{test_year}-12-31")
    output={}
    for name,(start,end) in ranges.items():
        groups,manifest=prepare_partition(bars,cfg.symbols,start,end,cfg)
        output[name]=(groups,manifest)
    return output

def fit_xgb(train,validation,cfg,seed,folder,identity):
    from xgboost import XGBClassifier
    folder=Path(folder); folder.mkdir(parents=True,exist_ok=True)
    binding=dict(identity=identity,scientific_config=cfg.scientific_dict(),seed=seed,
        train=dataset_identity(train),validation=dataset_identity(validation))
    binding_path=folder/"binding.json"
    if binding_path.exists() and json.loads(binding_path.read_text())!=binding:
        raise ValueError("XGBoost configuration/data mismatch; use a new output directory")
    write_json(binding_path,binding)
    if (folder/"model.json").exists() and (folder/"spec.json").exists():
        spec=json.loads((folder/"spec.json").read_text())
        model=XGBClassifier(); model.load_model(folder/"model.json")
        return model,float(spec["validation_score"])
    train_x,val_x=flat_features(train),flat_features(validation)
    candidates=[]
    for depth in [3,6]:
        for rate in [.03,.1]:
            model=XGBClassifier(n_estimators=300,max_depth=depth,learning_rate=rate,subsample=.8,
                colsample_bytree=.8,objective="multi:softprob",num_class=3,eval_metric="mlogloss",random_state=seed,n_jobs=4)
            trial_path=folder/f"depth{depth}_lr{rate}.json"
            if trial_path.exists(): model.load_model(trial_path)
            else:
                model.fit(train_x,train.manifest.y)
                with atomic_destination(trial_path) as temporary: model.save_model(temporary)
            score=metrics(validation.manifest.y,model.predict_proba(val_x))["macro_f1"]
            candidates.append((score,depth,rate,model))
    best=max(candidates,key=lambda x:x[0])
    with atomic_destination(folder/"model.json") as temporary: best[3].save_model(temporary)
    write_json(folder/"spec.json",dict(identity=identity,max_depth=best[1],learning_rate=best[2],n_estimators=300,seed=seed,validation_score=float(best[0])))
    return best[3],float(best[0])

def evaluation_frame(model,name,ds,cfg,temperature=1):
    if name=="xgboost":
        prob=np.clip(model.predict_proba(flat_features(ds)),1e-12,1)
        logits=np.log(prob); frame=ds.manifest.copy()
        for k,label in enumerate(["down","flat","up"]): frame[f"logit_{label}"]=logits[:,k]
    else: frame,logits=predict(model,ds,cfg)
    return probabilities(frame,logits,temperature),logits

def run_selection(partitions,cfg,folder,identity):
    folder=Path(folder); folder.mkdir(parents=True,exist_ok=True)
    identity=dict(origin=identity,scientific_config=cfg.scientific_dict(),
        splits={name:frame_digest(value[1]) for name,value in partitions.items()})
    scaler_path=folder/"scaler.pkl"
    if scaler_path.exists():
        if json.loads((folder/"identity.json").read_text())!=identity: raise ValueError("Cached scaler identity mismatch")
        with open(scaler_path,"rb") as stream: scaler=pickle.load(stream)
    else:
        write_json(folder/"identity.json",identity)
        scaler=fit_scaler(WindowDataset(*partitions["train"],images=False))
        with atomic_destination(scaler_path) as temporary:
            with open(temporary,"wb") as stream: pickle.dump(scaler,stream)
    counts={}
    for label,(_,manifest) in partitions.items():
        manifest.to_csv(folder/f"{label}_manifest.csv",index=False)
        multiplicity=manifest.groupby("available_at").size()
        counts[label]=dict(eligible_samples=len(manifest),class_counts={str(k):int(v) for k,v in manifest.y.value_counts().items()},
            unique_origins=len(multiplicity),singleton_origins=int(multiplicity.eq(1).sum()),
            instruments=manifest.symbol.value_counts().to_dict(),first_issue=manifest.timestamp.min(),last_issue=manifest.timestamp.max())
    write_json(folder/"dataset_statistics.json",counts)
    choices={}; val_predictions={}
    targets=[name for name in cfg.models if name!="ensemble"]
    for name in targets:
        train=dataset(*partitions["train"],scaler,cfg,name); validation=dataset(*partitions["validation"],scaler,cfg,name)
        if name=="xgboost":
            model,score=fit_xgb(train,validation,cfg,17,folder/name,identity)
            selected=dict(learning_rate=cfg.learning_rate,dropout=cfg.dropout,score=score,path=name)
        else:
            candidates=[]
            for lr in [1e-4,3e-4]:
                for dropout in [.1,.2]:
                    trial=replace(cfg,learning_rate=lr,dropout=dropout)
                    path=f"{name}/lr{lr}_drop{dropout}"
                    model=train_model(name,train,validation,trial,17,folder/path,identity)
                    frame,_=evaluation_frame(model,name,validation,trial)
                    score=metrics(frame.y,frame[["p_down","p_flat","p_up"]].to_numpy())["macro_f1"]
                    candidates.append(dict(learning_rate=lr,dropout=dropout,score=score,path=path))
                    del model
            selected=max(candidates,key=lambda value:value["score"])
            trial=replace(cfg,learning_rate=selected["learning_rate"],dropout=selected["dropout"])
            # train_model resumes a completed run; does not start fresh.
            model=train_model(name,train,validation,trial,17,folder/selected["path"],identity)
        chosen_cfg=replace(cfg,learning_rate=selected["learning_rate"],dropout=selected["dropout"])
        val_predictions[name],_=evaluation_frame(model,name,validation,chosen_cfg)
        calibration=dataset(*partitions["calibration"],scaler,cfg,name)
        cal_frame,cal_logits=evaluation_frame(model,name,calibration,chosen_cfg)
        temperature=calibrate(cal_logits,cal_frame.y.to_numpy())
        policy_ds=dataset(*partitions["policy"],scaler,cfg,name)
        policy_frame,_=evaluation_frame(model,name,policy_ds,chosen_cfg,temperature)
        threshold=select_policy(policy_frame,universe=cfg.symbols)
        policy_frame.to_csv(folder/f"{name}_policy_predictions.csv",index=False)
        choices[name]=dict(**selected,temperature=temperature,threshold=threshold)
        val_predictions[name].to_csv(folder/f"{name}_validation_predictions.csv",index=False)
        write_json(folder/"selection_progress.json",choices)
        del model
    if "ensemble" in cfg.models:
        if not all(name in choices for name in ["numeric_transformer","chart_cnn"]):
            raise ValueError("Ensemble requires numeric_transformer and chart_cnn in MODELS")
        a,b=val_predictions["numeric_transformer"],val_predictions["chart_cnn"]
        frame=average_predictions([a,b]); score=metrics(frame.y,frame[["p_down","p_flat","p_up"]].to_numpy())["macro_f1"]
        frame.to_csv(folder/"ensemble_validation_predictions.csv",index=False)
        # Ensemble has its own calibration on the designated calibration partition.
        component_frames={}
        for split in ["calibration","policy"]:
            pieces=[]
            for name in ["numeric_transformer","chart_cnn"]:
                selected=choices[name]; trial=replace(cfg,learning_rate=selected["learning_rate"],dropout=selected["dropout"])
                model=train_model(name,dataset(*partitions["train"],scaler,cfg,name),dataset(*partitions["validation"],scaler,cfg,name),trial,17,folder/selected["path"],identity)
                pieces.append(evaluation_frame(model,name,dataset(*partitions[split],scaler,cfg,name),trial)[0]); del model
            component_frames[split]=average_predictions(pieces)
        cf=component_frames["calibration"]; logits=np.log(cf[["p_down","p_flat","p_up"]].to_numpy().clip(1e-12,1))
        temp=calibrate(logits,cf.y.to_numpy()); pf=component_frames["policy"]
        pf=probabilities(pf,np.log(pf[["p_down","p_flat","p_up"]].to_numpy().clip(1e-12,1)),temp)
        choices["ensemble"]=dict(score=score,temperature=temp,threshold=select_policy(pf,universe=cfg.symbols))
    if not any(name in choices for name in NUMERIC) or not any(name in choices for name in CONVENTIONAL):
        raise ValueError("Selection requires at least one numerical and one conventional fusion comparator")
    comparators=[max([name for name in NUMERIC if name in choices],key=lambda name:choices[name]["score"]),
                 max([name for name in CONVENTIONAL if name in choices],key=lambda name:choices[name]["score"])]
    write_json(folder/"choices.json",dict(choices=choices,comparators=comparators))
    return scaler,choices,comparators

def average_predictions(frames):
    keys=["symbol","timestamp"]
    indexed=[f.set_index(keys).sort_index() for f in frames]
    if any(not indexed[0].index.equals(f.index) for f in indexed[1:]): raise ValueError("Ensemble keys differ")
    result=indexed[0].copy(); cols=["p_down","p_flat","p_up"]
    result[cols]=np.mean([f[cols].to_numpy() for f in indexed],axis=0)
    return result.reset_index()

def add_strata(frame,cfg,vol_threshold):
    frame=frame.copy(); frame["high_volatility"]=frame.volatility>vol_threshold
    if cfg.event_path:
        events=pd.read_csv(cfg.event_path)
        if not {"session","event","source_url"}.issubset(events): raise ValueError("Event file needs session,event,source_url")
        if events[["session","event","source_url"]].isna().any().any(): raise ValueError("Missing event metadata")
        if not events.event.isin(["FOMC","CPI"]).all(): raise ValueError("Only FOMC/CPI event labels are supported")
        if events.duplicated(["session","event"]).any(): raise ValueError("Duplicate session/event rows")
        pd.to_datetime(events.session,format="%Y-%m-%d",errors="raise")
        official=events.source_url.str.match(r"https://(www\.)?federalreserve\.gov/").where(
            events.event=="FOMC",events.source_url.str.match(r"https://(www\.)?bls\.gov/"))
        if not official.all():
            raise ValueError("FOMC/CPI strata require official Federal Reserve/BLS source URLs")
        destination=Path(cfg.output_dir)/"official_events.csv"
        destination.parent.mkdir(parents=True,exist_ok=True)
        events.to_csv(destination,index=False)
        write_json(destination.with_suffix(".json"),dict(source_hash=file_hash(cfg.event_path),
            status="Uploaded official-source URLs; human date/content verification required",rows=len(events)))
        frame["event_session"]=frame.session.isin(events.session.astype(str))
        for event in ["FOMC","CPI"]:
            frame[f"{event.lower()}_session"]=frame.session.isin(events.loc[events.event==event,"session"].astype(str))
    return frame

def save_evaluation(frame,folder,cfg,threshold,vol_threshold,seed):
    folder=Path(folder); folder.mkdir(parents=True,exist_ok=True)
    frame=add_strata(frame,cfg,vol_threshold); frame["seed"]=seed
    frame.to_csv(folder/"predictions.csv",index=False)
    report=metrics(frame.y,frame[["p_down","p_flat","p_up"]].to_numpy())
    report["risk_coverage"]=risk_coverage(frame)
    report["strata"]={}
    for field in ["high_volatility","event_session","fomc_session","cpi_session"]:
        if field in frame:
            for value,subset in frame.groupby(field):
                report["strata"][f"{field}={value}"]=metrics(subset.y,subset[["p_down","p_flat","p_up"]].to_numpy())
    if not cfg.event_path: report["event_status"]="pending official event calendar upload"
    report["economics"]={}
    if threshold is None: report["policy_status"]="No threshold met validation coverage; no trading superiority claim"
    else:
        for cost in cfg.costs_bps:
            universe=cfg.transfer_symbols if set(frame.symbol).issubset(set(cfg.transfer_symbols)) else cfg.symbols
            stats,daily=trading(frame,threshold,cost,universe=universe)
            report["economics"][str(cost)]=stats; daily.to_csv(folder/f"daily_cost{cost}.csv",index=False)
    write_json(folder/"metrics.json",report)
    return frame,report

def export_evidence(output_dir):
    root=Path(output_dir); archive=root/"vmi_evidence.zip"
    with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as package:
        for path in root.rglob("*"):
            if path.is_file() and path!=archive and "data_cache" not in path.parts and path.suffix not in [".pt",".pkl",".zip"]:
                package.write(path,path.relative_to(root))
    return str(archive)

def smoke(cfg):
    from .models import VMI,objective
    from .training import seed_all
    seed_all(17); folder=Path(cfg.output_dir)/"smoke"; folder.mkdir(parents=True,exist_ok=True)
    raw,meta=synthetic_bars(); bars,_=validate_bars(raw,meta)
    tiny=replace(cfg,max_samples=8)
    groups,manifest=prepare_partition(bars,["SPY","QQQ"],"2023-01-03","2023-03-31",tiny)
    ds=WindowDataset(groups,manifest); batch=next(iter(torch.utils.data.DataLoader(ds,batch_size=2)))
    model=VMI(len(FEATURES)); out=model(batch); loss,terms=objective(out,batch); loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert 0<=float(out["gate"].detach().min())<=float(out["gate"].detach().max())<=1
    checkpoint=folder/"fixture_model.pt"; torch.save(model.state_dict(),checkpoint)
    recovered=VMI(len(FEATURES)); recovered.load_state_dict(torch.load(checkpoint,weights_only=True)); recovered.eval(); model.eval()
    with torch.no_grad(): assert torch.allclose(model(batch)["logits"],recovered(batch)["logits"])
    result=dict(status="passed",synthetic=True,research_results=False,samples=len(ds),loss=float(loss.detach()),
        terms={k:float(v) for k,v in terms.items()},environment=environment(),latency=benchmark(model,ds,5))
    write_json(folder/"smoke.json",result)
    return result,ds

def _run(cfg,credentials=None,license_note=""):
    if cfg.lookback!=64 or cfg.horizon!=5: raise ValueError("Changing locked lookback/horizon requires a protocol revision")
    if cfg.effective_batch_size%cfg.batch_size: raise ValueError("Microbatch must divide effective batch size")
    if cfg.stage=="smoke": return smoke(cfg)[0]
    if cfg.stage=="export": return {"archive":export_evidence(cfg.output_dir)}
    if cfg.stage not in ["pilot","development","final"]: raise ValueError("Unknown stage")
    if not set(cfg.models).issubset(set(MODEL_NAMES+["xgboost"])) or not set(cfg.ablations).issubset(set(ABLATIONS)):
        raise ValueError("Unknown model/ablation; revise the protocol instead of silently substituting")
    if cfg.stage=="development" and "vmi" not in cfg.models: raise ValueError("Development must include vmi")
    root=Path(cfg.output_dir); root.mkdir(parents=True,exist_ok=True)
    if cfg.stage=="final":
        frozen_path=Path(cfg.freeze_path)
        if not frozen_path.is_file(): raise ValueError("Final stage requires development/frozen.json")
        frozen=json.loads(frozen_path.read_text())
        if digest(frozen["payload"])!=frozen["sha256"]: raise ValueError("Frozen protocol has been edited")
        if frozen["payload"]["source_hash"]!=source_hash(): raise ValueError("Source changed after protocol freeze; rerun development")
        experiment_root=frozen_path.parent.parent
        missing_folds=[year for year in frozen["payload"].get("historical_folds_required",[2022,2023,2024])
                       if not (experiment_root/"historical"/str(year)/"choices.json").is_file()]
        if missing_folds:
            raise ValueError(f"Final stage requires restored completed historical folds: {missing_folds}")
        from .verification import verify_before_final
        if root.resolve()!=experiment_root.resolve():
            raise ValueError("Final must use the frozen run directory")
        verify_before_final(experiment_root, source_hash())
    access_cfg=replace(cfg,symbols=["SPY","QQQ"]) if cfg.stage=="pilot" else cfg
    bars,meta=obtain_data(access_cfg,credentials,license_note)
    identity=dict(source_hash=source_hash(),data_hash=base_data_hash(bars,meta,access_cfg.symbols),protocol="vmi-0.2",synthetic=False)
    write_json(root/"environment.json",environment()); write_json(root/"requested_config.json",cfg.dict())
    if cfg.stage=="pilot":
        pilot=replace(cfg,symbols=["SPY","QQQ"],max_samples=cfg.max_samples or 256,epochs=min(cfg.epochs,2))
        from .pilot import run_pilot_matrix
        return run_pilot_matrix(parts(bars,pilot),pilot,root/"pilot",identity,synthetic=False)
    if cfg.max_samples: raise ValueError("Full experiments must not cap samples")
    if cfg.stage=="development":
        ps=parts(bars,cfg); folder=root/"development"
        scaler,choices,comparators=run_selection(ps,cfg,folder,identity)
        from .mechanism import development_check
        development_check(ps, scaler, cfg, choices, folder)
        selected_files = ["mechanism.json","choices.json","identity.json"]
        for name, decision in choices.items():
            if name == "ensemble": continue
            selected_files.extend(f"{decision['path']}/{suffix}" for suffix in
                                  ("spec.json","model.json" if name=="xgboost" else "best.pt"))
        vol_threshold=float(ps["train"][1].volatility.quantile(.9))
        # Historical folds are explicit runnable companion stages, not silently reported as completed.
        payload=dict(source_hash=source_hash(),identity=identity,config=cfg.dict(),choices=choices,
            scaler_sha256=file_hash(folder/"scaler.pkl"),
            selected_hashes={key:file_hash(folder/key) for key in selected_files},
            comparators=comparators,volatility_threshold=vol_threshold,selection_year=2024,
            ablations=cfg.ablations,historical_folds_required=[2022,2023,2024],
            majority_class=int(ps["train"][1].y.mode().iloc[0]),
            final_test_year=2025,created_at=pd.Timestamp.now(tz="UTC").isoformat())
        write_json(folder/"frozen.json",dict(payload=payload,sha256=digest(payload)))
        return {"freeze":str(folder/"frozen.json"),"comparators":comparators,"choices":choices,
                "next":"Review the gate intervention, complete and audit the historical folds, then use the locked protocol."}
    payload=frozen["payload"]
    if identity!=payload["identity"]: raise ValueError("Data/provenance changed after freeze")
    original=Config(**payload["config"])
    final_cfg=replace(original,stage="final",output_dir=cfg.output_dir,data_path=cfg.data_path,
        metadata_path=cfg.metadata_path,event_path=cfg.event_path,freeze_path=cfg.freeze_path,num_workers=cfg.num_workers)
    ps=parts(bars,final_cfg,test_year=2025)
    with open(frozen_path.parent/"scaler.pkl","rb") as stream: scaler=pickle.load(stream)
    transfer=prepare_partition(bars,final_cfg.transfer_symbols,"2025-01-01","2025-12-31",final_cfg)
    (root/"final").mkdir(parents=True,exist_ok=True)
    ps["test"][1].to_csv(root/"final"/"test_manifest.csv",index=False)
    transfer[1].to_csv(root/"final"/"transfer_manifest.csv",index=False)
    choices=payload["choices"]; full_predictions={}; rows=[]
    def retain_primary(name,split,frame):
        if split=="test" and name in ["vmi",*payload["comparators"]]:
            cols=["symbol","timestamp","session","seed","y","p_down","p_flat","p_up"]
            full_predictions.setdefault((name,split),[]).append(frame[cols].copy())
    targets=[name for name in choices if name!="ensemble"]+[f"vmi_{a}" for a in final_cfg.ablations]
    for seed in final_cfg.seeds:
        for name in targets:
            selected=choices["vmi"] if name.startswith("vmi_") else choices[name]
            trial=replace(final_cfg,learning_rate=selected["learning_rate"],dropout=selected["dropout"])
            train=dataset(*ps["train"],scaler,trial,name); val=dataset(*ps["validation"],scaler,trial,name)
            folder=root/"final"/name/f"seed{seed}"
            if name=="xgboost":
                from xgboost import XGBClassifier
                # Freeze seed17-selected XGBoost settings; never retune other seeds.
                spec=json.loads((frozen_path.parent/selected["path"]/"spec.json").read_text())
                model=XGBClassifier(n_estimators=300,max_depth=spec["max_depth"],learning_rate=spec["learning_rate"],
                    subsample=.8,colsample_bytree=.8,objective="multi:softprob",num_class=3,random_state=seed,n_jobs=4)
                model_path=folder/"model.json"; model_path.parent.mkdir(parents=True,exist_ok=True)
                binding=dict(freeze=frozen["sha256"],seed=seed,train=dataset_identity(train),validation=dataset_identity(val))
                binding_path=folder/"binding.json"
                if binding_path.exists() and json.loads(binding_path.read_text())!=binding:
                    raise ValueError("Final XGBoost checkpoint/freeze mismatch")
                write_json(binding_path,binding)
                if model_path.exists(): model.load_model(model_path)
                else:
                    model.fit(flat_features(train),train.manifest.y)
                    with atomic_destination(model_path) as temporary: model.save_model(temporary)
                write_json(folder/"spec.json",spec|dict(seed=seed))
            else: model=train_model(name,train,val,trial,seed,folder,identity)
            cal=dataset(*ps["calibration"],scaler,trial,name)
            cal_frame,logits=evaluation_frame(model,name,cal,trial); temp=calibrate(logits,cal_frame.y.to_numpy())
            policy_frame,_=evaluation_frame(model,name,dataset(*ps["policy"],scaler,trial,name),trial,temp)
            threshold=select_policy(policy_frame,universe=final_cfg.symbols)
            write_json(folder/"decision.json",dict(temperature=temp,threshold=threshold))
            for split,source in [("test",ps["test"]),("transfer",transfer)]:
                frame,_=evaluation_frame(model,name,dataset(*source,scaler,trial,name),trial,temp)
                frame,report=save_evaluation(frame,folder/split,trial,threshold,payload["volatility_threshold"],seed)
                rows.append(dict(model=name,seed=seed,split=split,macro_f1=report["macro_f1"],mcc=report["mcc"],ece=report["ece"]))
                retain_primary(name,split,frame)
                if name not in NUMERIC:
                    styled=dataset(*source,scaler,trial,name,styles=[2,3])
                    changed,_=evaluation_frame(model,name,styled,trial,temp)
                    save_evaluation(changed,folder/f"{split}_heldout_style",trial,threshold,payload["volatility_threshold"],seed)
            if name!="xgboost": write_json(folder/"latency.json",benchmark(model,dataset(*ps["test"],scaler,trial,name)))
            del model
        if "ensemble" in choices:
            # Independently calibrate the mean-probability ensemble, not mean component temperatures.
            ensemble_frames={}
            for split in ["calibration","policy","test","transfer","test_heldout_style","transfer_heldout_style"]:
                pieces=[]
                for name in ["numeric_transformer","chart_cnn"]:
                    s=choices[name]; trial=replace(final_cfg,learning_rate=s["learning_rate"],dropout=s["dropout"])
                    model=train_model(name,dataset(*ps["train"],scaler,trial,name),dataset(*ps["validation"],scaler,trial,name),trial,seed,root/"final"/name/f"seed{seed}",identity)
                    base_split=split.removesuffix("_heldout_style")
                    source=transfer if base_split=="transfer" else ps[base_split]
                    styles=[2,3] if split.endswith("_heldout_style") else None
                    pieces.append(evaluation_frame(model,name,dataset(*source,scaler,trial,name,styles=styles),trial)[0]); del model
                ensemble_frames[split]=average_predictions(pieces)
            ef=ensemble_frames["calibration"]; temp=calibrate(np.log(ef[["p_down","p_flat","p_up"]].to_numpy().clip(1e-12,1)),ef.y.to_numpy())
            def ep(split):
                ef=ensemble_frames[split]; return probabilities(ef,np.log(ef[["p_down","p_flat","p_up"]].to_numpy().clip(1e-12,1)),temp)
            threshold=select_policy(ep("policy"),universe=final_cfg.symbols)
            write_json(root/"final"/"ensemble"/f"seed{seed}"/"decision.json",dict(temperature=temp,threshold=threshold))
            for split in ["test","transfer"]:
                frame,report=save_evaluation(ep(split),root/"final"/"ensemble"/f"seed{seed}"/split,final_cfg,threshold,payload["volatility_threshold"],seed)
                retain_primary("ensemble",split,frame)
                rows.append(dict(model="ensemble",seed=seed,split=split,macro_f1=report["macro_f1"],mcc=report["mcc"],ece=report["ece"]))
                save_evaluation(ep(f"{split}_heldout_style"),root/"final"/"ensemble"/f"seed{seed}"/f"{split}_heldout_style",final_cfg,threshold,payload["volatility_threshold"],seed)
        for split,source in [("test",ps["test"]),("transfer",transfer)]:
            frame=source[1].copy(); baseline=np.zeros((len(frame),3)); baseline[:,payload["majority_class"]]=1
            for k,label in enumerate(["down","flat","up"]): frame[f"p_{label}"]=baseline[:,k]
            _,report=save_evaluation(frame,root/"final"/"majority"/f"seed{seed}"/split,final_cfg,None,payload["volatility_threshold"],seed)
            rows.append(dict(model="majority",seed=seed,split=split,macro_f1=report["macro_f1"],mcc=report["mcc"],ece=report["ece"]))
        pd.DataFrame(rows).to_csv(root/"final"/"summary.csv",index=False)
    comparisons=[]
    for block in [5,20]:
        reports=[]
        for comparator in payload["comparators"]:
            report=paired_bootstrap(pd.concat(full_predictions[("vmi","test")]),pd.concat(full_predictions[(comparator,"test")]),
                final_cfg.bootstrap_repetitions,block)
            report["comparator"]=comparator; reports.append(report)
        for report,adjusted in zip(reports,holm([r["p"] for r in reports])): report["holm_p"]=adjusted
        comparisons.extend(reports)
    write_json(root/"final"/"primary_comparisons.json",comparisons)
    return {"summary":str(root/"final"/"summary.csv"),"archive":export_evidence(root)}

def run_historical_fold(cfg,test_year,credentials=None,license_note=""):
    if test_year not in [2022,2023,2024]: raise ValueError("Development test years are 2022,2023,2024 only")
    dev=replace(cfg,stage="development",max_samples=0)
    bars,meta=obtain_data(dev,credentials,license_note)
    ps=parts(bars,dev,selection_year=test_year-1,test_year=test_year)
    folder=Path(cfg.output_dir)/"historical"/str(test_year)
    identity=dict(source_hash=source_hash(),data_hash=base_data_hash(bars,meta,dev.symbols),protocol="vmi-0.2",test_year=test_year)
    scaler,choices,_=run_selection(ps,dev,folder,identity)
    identity=json.loads((folder/"identity.json").read_text())
    # Fold endpoints are independent held-out years; do not mix with the locked 2025 comparison.
    raw_test={}
    for name,selected in choices.items():
        if name=="ensemble": continue
        trial=replace(dev,learning_rate=selected["learning_rate"],dropout=selected["dropout"])
        train=dataset(*ps["train"],scaler,trial,name); val=dataset(*ps["validation"],scaler,trial,name)
        if name=="xgboost":
            from xgboost import XGBClassifier
            model=XGBClassifier(); model.load_model(folder/selected["path"]/"model.json")
        else: model=train_model(name,train,val,trial,17,folder/selected["path"],identity)
        ds=dataset(*ps["test"],scaler,trial,name)
        raw,logits=evaluation_frame(model,name,ds,trial)
        if name in ("numeric_transformer","chart_cnn"): raw_test[name]=raw
        frame=probabilities(raw,logits,selected["temperature"])
        save_evaluation(frame,folder/name/"test",trial,selected["threshold"],float(ps["train"][1].volatility.quantile(.9)),17)
        del model
    if "ensemble" in choices:
        ef=average_predictions([raw_test["numeric_transformer"],raw_test["chart_cnn"]])
        ef=probabilities(ef,np.log(ef[["p_down","p_flat","p_up"]].to_numpy().clip(1e-12,1)),choices["ensemble"]["temperature"])
        save_evaluation(ef,folder/"ensemble"/"test",dev,choices["ensemble"]["threshold"],float(ps["train"][1].volatility.quantile(.9)),17)
    return {"fold":test_year,"folder":str(folder)}


def run(cfg,credentials=None,license_note=""):
    """Record non-training failures too, without exposing credentials or changing the error."""
    try: return _run(cfg,credentials,license_note)
    except Exception as exc:
        folder=Path(cfg.output_dir)/"failures"
        write_json(folder/f"{cfg.stage}_{pd.Timestamp.now(tz='UTC').value}.json",dict(
            stage=cfg.stage,type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc()))
        raise
