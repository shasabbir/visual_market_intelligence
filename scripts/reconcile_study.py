"""Recompute the locked study from local evidence. Export only aggregates and hashes."""
from pathlib import Path
import sys
import itertools
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from vmi.artifacts import write_json
from vmi.config import Config
from vmi.data import read_table,file_hash
from vmi.config import digest
from vmi.runner import source_hash, NUMERIC
from vmi.evaluation import metrics,paired_bootstrap,holm
from vmi.verification import PROBS, verify_before_final, read_json, require, compare, check_predictions

RUN=ROOT/"outputs/workstation_study"
OUT=ROOT/"results/market_study"
FIELDS=["macro_f1","mcc","accuracy","nll","brier","ece"]


def check_final_manifest(frame,symbols,threshold):
    require(set(frame.symbol)==set(symbols),"Missing test instruments")
    require(all(frame[col].str.startswith("2025-").all() for col in ("session","feature_start","label_end")),
            "Incorrect test period")
    r=np.log(frame.exit/frame.entry)
    require(np.allclose(r,frame.log_return,atol=1e-12,rtol=1e-10) and
            np.array_equal(frame.y,np.where(r>threshold,2,np.where(r < -threshold,0,1))),"Bad labels")


def inspect_style(original,changed):
    keys=["symbol","timestamp"]
    left,right=[f.set_index(keys).sort_index() for f in (original,changed)]
    require(left.index.equals(right.index) and left.index.is_unique,"Style keys differ")
    a,b=[f[PROBS].to_numpy() for f in (left,right)]
    return dict(flip_rate=float(np.mean(a.argmax(1)!=b.argmax(1))),
                mean_tv=float(np.mean(np.abs(a-b).sum(1))/2))


def resource_summary(run):
    rows=[]
    for section in ["development","historical/2022","historical/2023","historical/2024","final"]:
        folder=run/section
        for runtime in sorted(folder.rglob("runtime.json")):
            job=runtime.parent
            spec=read_json(job/"spec.json")
            resource=read_json(runtime)
            history=read_json(job/"history.json")
            row=dict(stage=section,trial=job.relative_to(folder).as_posix(),model=spec["model"],
                     seed=spec["seed"],epochs=len(history),parameters=resource["parameters"],
                     seconds=sum(h["epoch_seconds_including_validation"] for h in history),
                     updates=sum(h["finite_gradient_updates"] for h in history),
                     skips=sum(h["amp_overflow_updates"] for h in history),
                     training_examples=sum(h["processed_training_samples"] for h in history),
                     gpu_bytes=resource["peak_gpu_bytes"],shuffled_fraction=resource["shuffled_pairing_fraction"])
            if (job/"latency.json").exists():
                latency=read_json(job/"latency.json")
                row.update(median_ms=latency["median_ms"],p95_ms=latency["p95_ms"])
            rows.append(row)
    resources=pd.DataFrame(rows)
    require(resources.groupby("stage").size().to_dict()=={"development":41,"historical/2022":40,
            "historical/2023":40,"historical/2024":40,"final":72},"Missing neural runtime evidence")
    return resources


def reconcile(run=RUN,out=OUT):
    dev=run/"development"
    final=run/"final"
    provenance=read_json(run/"provenance.json")
    require(provenance["provider"]=="Alpaca" and provenance["feed"]=="sip" and not provenance.get("synthetic"),
            "Expected market evidence")
    prior=read_json(run/"before_final_verification.json")
    audit=verify_before_final(run,source_hash())
    require(audit==prior,"Historical evidence changed since authorization")
    frozen=read_json(dev/"frozen.json")["payload"]
    cfg=Config(**frozen["config"])
    files=provenance["input_hashes"]
    require(set(files)=={f"{s}_{y}.csv" for s in cfg.symbols for y in range(2018,2026)}
            | {f"{s}_2025.csv" for s in cfg.transfer_symbols},"Missing data sources")
    for name,sha in files.items():
        require(file_hash(run/"data_cache/alpaca_sip_15min"/name)==sha,"Input identity mismatch")
    names=cfg.models+["vmi_"+a for a in cfg.ablations]+["majority"]
    universe={"test":cfg.symbols,"transfer":cfg.transfer_symbols}
    summary=read_table(final/"summary.csv")
    keys=["model","seed","split"]
    expected=set(itertools.product(names,cfg.seeds,universe))
    require(len(summary)==len(expected)==162 and set(summary[keys].itertuples(index=False,name=None))==expected,
            "Final coverage mismatch")
    manifests={s:read_table(final/(s+"_manifest.csv")) for s in universe}
    for split,frame in manifests.items():
        check_final_manifest(frame,universe[split],cfg.label_threshold)
    methods=["vmi",*frozen["comparators"]]
    primary={name:[] for name in methods}
    records=[]; style=[]; instrument=[]; economics=[]; historical=[]; choices=[]; diagnostics=[]
    for year,reports in audit["folds"].items():
        folder=run/"historical"/year
        selected=read_json(folder/"choices.json")
        for name,report in reports.items():
            values=read_json(folder/name/"test/metrics.json")
            historical.append(dict(year=year,model=name,selected=name in selected["comparators"],
                n=report["samples"],**{k:values[k] for k in FIELDS}))
    for row in summary.itertuples(index=False):
        name,seed,split=row.model,row.seed,row.split
        job=final/name/f"seed{seed}"
        case=dict(model=name,seed=int(seed),split=split)
        decision={"threshold":None} if name=="majority" else read_json(job/"decision.json")
        if split=="test":
            choices.append(dict(model=name,seed=int(seed),**decision))
        original=None
        for variant in (["standard"] if name in NUMERIC+["majority"] else ["standard","alternate"]):
            path=job/(split if variant=="standard" else split+"_heldout_style")
            record=check_predictions(path,manifests[split],seed,decision,cfg,universe[split])
            m=read_json(path/"metrics.json")
            pred=read_table(path/"predictions.csv")
            require(np.array_equal(pred.high_volatility,pred.volatility>frozen["volatility_threshold"]),
                    "Volatility stratum mismatch")
            if name=="majority":
                require((pred[PROBS].to_numpy().argmax(1)==frozen["majority_class"]).all(),"Wrong majority")
            info=dict(**case,style=variant)
            records.append(dict(**info,n=len(pred),**{k:m[k] for k in FIELDS},
                **{c+"_f1":m["classwise"][c]["f1-score"] for c in ("down","flat","up")},
                high_vol_f1=m["strata"].get("high_volatility=True",{}).get("macro_f1"),
                **{k:v for k,v in record.items() if k.endswith("sha256")}))
            for stats in m["economics"].values():
                economics.append(dict(**info,threshold=decision["threshold"],**stats))
            if variant=="standard":
                original=pred
                compare({k:m[k] for k in ("macro_f1","mcc","ece")},row._asdict(),str(case))
                if name in methods:
                    if split=="test":
                        primary[name].append(pred[["symbol","timestamp","session","seed","y",*PROBS]].copy())
                    for symbol,part in pred.groupby("symbol"):
                        result=metrics(part.y,part[PROBS].to_numpy())
                        instrument.append(dict(**case,symbol=symbol,n=len(part),**{k:result[k] for k in FIELDS}))
            else:
                style.append(dict(**case,**inspect_style(original,pred)))
            if name=="vmi" or name.startswith("vmi_"):
                fields=["grounding_mae","render_disagreement","gate_mean","ohlc_violation_rate"]
                diagnostics.append(dict(**info,**{k:float(pred[k].mean()) for k in fields}))
        print(name,seed,split,"verified",flush=True)
    comparisons=[]
    for length in (5,20):
        family=[]
        for name in methods[1:]:
            result=paired_bootstrap(pd.concat(primary["vmi"]),pd.concat(primary[name]),
                                    cfg.bootstrap_repetitions,length)
            family.append(dict(comparator=name,**result))
        for report,p in zip(family,holm([f["p"] for f in family])):
            report["holm_p"]=p
        comparisons.extend(family)
    compare(comparisons,read_json(final/"primary_comparisons.json"),"primary inference")
    require(len(records)==294 and len(style)==132,"Missing style stress test")
    out.mkdir(parents=True,exist_ok=True)
    resource_summary(run).to_csv(out/"resources.csv",index=False)
    write_json(out/"model_selection.json",dict(
        development=read_json(dev/"choices.json"),historical={str(y):read_json(
            run/f"historical/{y}/choices.json") for y in (2022,2023,2024)}))
    for key,rows in [("model_metrics",records),("style",style),("by_symbol",instrument),
                     ("historical",historical),("decisions",choices),("diagnostics",diagnostics)]:
        pd.DataFrame(rows).to_csv(out/(key+".csv"),index=False)
    pd.DataFrame(economics,columns=None if economics else
                 ["model","seed","split","style","threshold","cost_bps_per_side","net_return"]).to_csv(
                     out/"backtests.csv",index=False)
    write_json(out/"comparisons.json",comparisons)
    write_json(out/"development_gate.json",read_json(dev/"mechanism.json"))
    write_json(out/"sample_counts.json",dict(development=read_json(dev/"dataset_statistics.json"),
                historical={str(y):read_json(run/f"historical/{y}/dataset_statistics.json") for y in (2022,2023,2024)},
                final={k:dict(n=len(f),sessions=f.session.nunique(),classes=f.y.value_counts().to_dict(),
                              instruments=f.symbol.value_counts().to_dict()) for k,f in manifests.items()}))
    write_json(out/"verification.json",dict(source=audit["source_hash"],freeze=audit["freeze"],
               inputs_sha256=digest(files),extraction_utc=provenance["extracted_at"],
               development_data=audit["data_hash"],final_manifest_hashes={
                   k:file_hash(final/(k+"_manifest.csv")) for k in universe},
               provider=provenance["provider"],feed=provenance["feed"],data_quality=read_json(run/"data_quality.json"),
               seed_models=len(choices),standard=len(summary),alternate=len(style),historical=len(historical),
               backtest_rows=len(economics),comparisons=len(comparisons)))
    print("Reconciled all panels and saved aggregate evidence.")


if __name__=="__main__":
    reconcile()
