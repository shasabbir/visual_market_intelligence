"""Engineering acceptance matrix. A pilot is never final scientific evidence."""
from pathlib import Path
from dataclasses import replace
import json
import time
import pickle
import traceback
import shutil
import numpy as np
import pandas as pd
import torch
from scipy.special import softmax
from .config import digest
from .artifacts import write_json,atomic_destination,frame_digest
from .data import WindowDataset,fit_scaler,synthetic_bars,validate_bars,prepare_partition
from .training import train_model,environment,benchmark
from .evaluation import metrics,calibrate,select_policy
from .reconciliation import reconcile_predictions


def _run_pilot_matrix(partitions,cfg,folder,identity,synthetic=False):
    from .runner import dataset,evaluation_frame,fit_xgb,save_evaluation,average_predictions,probabilities
    folder=Path(folder); folder.mkdir(parents=True,exist_ok=True)
    started=time.perf_counter()
    binding=dict(origin=identity,config=cfg.scientific_dict(),synthetic=bool(synthetic),
        manifests={label:frame_digest(value[1]) for label,value in partitions.items()})
    binding_path=folder/"binding.json"
    if binding_path.exists() and json.loads(binding_path.read_text())!=binding:
        raise ValueError("Pilot inputs/configuration changed; preserve this pilot and use a new output directory")
    write_json(binding_path,binding); write_json(folder/"environment.json",environment())
    source_folder=folder/"source_snapshot"/"vmi"; source_folder.mkdir(parents=True,exist_ok=True)
    for path in Path(__file__).parent.glob("*.py"): shutil.copy2(path,source_folder/path.name)
    write_json(folder/"config.json",cfg.dict())
    write_json(folder/"provenance.json",dict(synthetic=synthetic,research_results=False,source=identity))
    for label,(_,manifest) in partitions.items(): manifest.to_csv(folder/f"{label}_manifest.csv",index=False)
    scaler_path=folder/"scaler.pkl"
    if scaler_path.exists():
        with open(scaler_path,"rb") as stream: scaler=pickle.load(stream)
    else:
        scaler=fit_scaler(WindowDataset(*partitions["train"],images=False))
        with atomic_destination(scaler_path) as temporary:
            with open(temporary,"wb") as stream: pickle.dump(scaler,stream)
    volatility=float(partitions["train"][1].volatility.quantile(.9))
    targets=[name for name in cfg.models if name!="ensemble"]+[f"vmi_{name}" for name in cfg.ablations]
    if len(set(targets))!=len(targets): raise ValueError("Duplicate pilot model names")
    reports=[]; component_frames={}; status={}
    for name in targets:
        job=folder/name
        try:
            train=dataset(*partitions["train"],scaler,cfg,name)
            validation=dataset(*partitions["validation"],scaler,cfg,name)
            job_started=time.perf_counter()
            if name=="xgboost": model,_=fit_xgb(train,validation,cfg,17,job,binding)
            else: model=train_model(name,train,validation,cfg,17,job,binding)
            raw={}
            for split in ["validation","calibration","policy"]:
                raw[split]=evaluation_frame(model,name,dataset(*partitions[split],scaler,cfg,name),cfg)[0]
            cal=raw["calibration"]
            temperature=calibrate(cal[["logit_down","logit_flat","logit_up"]].to_numpy(),cal.y.to_numpy())
            calibrated=probabilities(raw["policy"],raw["policy"][["logit_down","logit_flat","logit_up"]].to_numpy(),temperature)
            threshold=select_policy(calibrated,universe=cfg.symbols)
            write_json(job/"decision.json",dict(temperature=temperature,threshold=threshold,synthetic=synthetic))
            for split,frame in raw.items():
                scaled=probabilities(frame,frame[["logit_down","logit_flat","logit_up"]].to_numpy(),temperature)
                reconcile_predictions(scaled,partitions[split][1])
                # These development partitions are diagnostics, never locked-test results.
                _,report=save_evaluation(scaled,job/split,cfg,threshold if split=="policy" else None,volatility,17)
                reports.append(dict(model=name,split=split,macro_f1=report["macro_f1"],mcc=report["mcc"],
                    synthetic=synthetic,research_results=False))
            if name in ["numeric_transformer","chart_cnn"]: component_frames[name]=raw
            if name!="xgboost":
                write_json(job/"latency.json",benchmark(model,validation,repetitions=10))
                if not getattr(model,"numeric_only",False):
                    styled=dataset(*partitions["validation"],scaler,cfg,name,styles=[2,3])
                    raw_styled,_=evaluation_frame(model,name,styled,cfg)
                    raw["validation_heldout_style"]=raw_styled
                    changed=probabilities(raw_styled,raw_styled[["logit_down","logit_flat","logit_up"]].to_numpy(),temperature)
                    reconcile_predictions(changed,partitions["validation"][1])
                    save_evaluation(changed,job/"validation_heldout_style",cfg,None,volatility,17)
                    original=probabilities(raw["validation"],raw["validation"][["logit_down","logit_flat","logit_up"]].to_numpy(),temperature)
                    cols=["p_down","p_flat","p_up"]
                    write_json(job/"style_sensitivity.json",dict(
                        mean_probability_l1=float(np.abs(changed[cols].to_numpy()-original[cols].to_numpy()).sum(1).mean()),
                        prediction_flip_rate=float((changed[cols].to_numpy().argmax(1)!=original[cols].to_numpy().argmax(1)).mean()),
                        synthetic=synthetic))
            status[name]=dict(status="passed",elapsed_seconds=time.perf_counter()-job_started,
                training_samples=len(train),validation_samples=len(validation),
                shuffled_fraction=float((train.pairing!=np.arange(len(train))).mean()) if train.shuffled else None)
            print(f"PILOT {name}: passed",flush=True)
            del model,train,validation
        except Exception as exc:
            status[name]=dict(status="failed",type=type(exc).__name__,message=str(exc))
            write_json(job/"pilot_failure.json",dict(**status[name],traceback=traceback.format_exc()))
            print(f"PILOT {name}: FAILED {type(exc).__name__}: {exc}",flush=True)
        write_json(folder/"progress.json",status)
        pd.DataFrame(reports).to_csv(folder/"summary.csv",index=False)
    if "ensemble" in cfg.models:
        if set(component_frames)!={"numeric_transformer","chart_cnn"}:
            status["ensemble"]=dict(status="failed",message="Required components did not pass")
        else:
            raw={split:average_predictions([component_frames[name].get(split,component_frames[name][split.removesuffix("_heldout_style")]) for name in component_frames])
                 for split in ["validation","calibration","policy","validation_heldout_style"]}
            cal=raw["calibration"]; cols=["p_down","p_flat","p_up"]
            temp=calibrate(np.log(cal[cols].to_numpy().clip(1e-12,1)),cal.y.to_numpy())
            scaled={split:probabilities(frame,np.log(frame[cols].to_numpy().clip(1e-12,1)),temp) for split,frame in raw.items()}
            threshold=select_policy(scaled["policy"],universe=cfg.symbols)
            write_json(folder/"ensemble"/"decision.json",dict(temperature=temp,threshold=threshold))
            for split,frame in scaled.items():
                reconcile_predictions(frame,partitions[split.removesuffix("_heldout_style")][1])
                _,report=save_evaluation(frame,folder/"ensemble"/split,cfg,threshold if split=="policy" else None,volatility,17)
                reports.append(dict(model="ensemble",split=split,macro_f1=report["macro_f1"],mcc=report["mcc"],synthetic=synthetic,research_results=False))
            status["ensemble"]=dict(status="passed")
    result=dict(status="passed" if all(row["status"]=="passed" for row in status.values()) else "failed",
        synthetic=synthetic,research_results=False,elapsed_seconds=time.perf_counter()-started,
        jobs=status,executed=len(status),failed=[name for name,row in status.items() if row["status"]!="passed"],
        training_samples=len(partitions["train"][1]),validation_samples=len(partitions["validation"][1]),
        final_test_executed=False,market_pilot_status="not run: synthetic engineering fixtures only" if synthetic else "pilot diagnostics only; review before development",
        ablation_interpretation={"no_grounding_loss":"untrained-decoder negative control, not a clean standalone mechanism removal",
            "no_visual_objectives":"joint loss-removal stress test with an untrained reliability decoder",
            "no_grounding_mechanism":"remove grounding objective AND both reconstruction-derived gate descriptors"})
    pd.DataFrame(reports).to_csv(folder/"summary.csv",index=False)
    write_json(folder/"pilot.json",result)
    return result


def run_pilot_matrix(partitions,cfg,folder,identity,synthetic=False):
    try: return _run_pilot_matrix(partitions,cfg,folder,identity,synthetic)
    except Exception as exc:
        write_json(Path(folder)/"matrix_failure.json",dict(status="failed",synthetic=synthetic,research_results=False,
            type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc()))
        raise


def engineering_partitions(cfg):
    """Four separate synthetic years. No 2025 data or final runner is used."""
    intervals=dict(train=("2021-01-04","2021-03-31"),validation=("2022-01-03","2022-03-31"),
        calibration=("2023-01-03","2023-03-31"),policy=("2024-01-02","2024-03-28"))
    partitions={}
    for index,(label,(start,end)) in enumerate(intervals.items()):
        raw,meta=synthetic_bars(start,end,seed=100+index)
        bars,_=validate_bars(raw,meta)
        partitions[label]=prepare_partition(bars,["SPY","QQQ"],start,end,cfg)
    return partitions
