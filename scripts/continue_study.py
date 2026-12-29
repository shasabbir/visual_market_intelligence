"""Use fresh vmi-gpu kernels in order, resuming this workstation's audited run."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.execute_local import execute, RUN
from vmi.artifacts import frame_digest, write_json
from vmi.config import Config, digest
from vmi.data import file_hash, read_table
from vmi.reconciliation import reconcile_predictions
from vmi.runner import source_hash
from vmi.verification import read_json, verify_selection, verify_before_final, require, check_predictions

PILOT=RUN.with_name(RUN.name+"_pilot")
STATE=ROOT/"outputs"/"workstation_progress"
SOURCE=source_hash()
NOTEBOOK=file_hash(ROOT/"vmi_local.ipynb")


def log(action, **details):
    event=dict(utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),action=action,
               source=SOURCE,notebook=NOTEBOOK,**details)
    print(event,flush=True)
    write_json(STATE/"latest.json",event)
    return event


def verify_history(folder):
    for history in folder.rglob("history.json"):
        records=read_json(history)
        runtime=read_json(history.with_name("runtime.json"))
        require(runtime["peak_gpu_bytes"] and runtime["environment"]["gpu"],"Missing GPU evidence")
        require(records and all(r["finite_gradient_updates"]>0 for r in records),"Invalid training history")


def verify_fit(folder, year=None):
    identity=read_json(folder/"identity.json")
    origin=identity["origin"]
    require(origin["source_hash"]==SOURCE and origin.get("test_year")==year, "Run changed")
    cfg=Config(stage="development")
    require(identity["scientific_config"]==cfg.scientific_dict(),"Study settings changed")
    selections=verify_selection(folder,identity,cfg)
    stats=read_json(folder/"dataset_statistics.json")
    for label, sha in identity["splits"].items():
        manifest=read_table(folder/f"{label}_manifest.csv")
        require(frame_digest(manifest)==sha and len(manifest)==stats[label]["eligible_samples"],
                f"Manifest mismatch for {label}")
        require(set(manifest.symbol)==set(cfg.symbols),f"Incomplete {label} universe")
        if label=="validation":
            for name in cfg.models:
                reconcile_predictions(read_table(folder/f"{name}_validation_predictions.csv"),manifest)
        if label=="test":
            for name,decision in selections["choices"].items():
                check_predictions(folder/name/"test",manifest,17,decision,cfg,cfg.symbols)
    verify_history(folder)
    if year:
        require(origin["data_hash"]==read_json(RUN/"development/identity.json")["origin"]["data_hash"],
                "Fold data changed")
    else:
        frozen=read_json(folder/"frozen.json")
        payload=frozen["payload"]
        require(frozen["sha256"]==digest(payload) and payload["identity"]==origin,
                "Development binding mismatch")
        require(payload["scaler_sha256"]==file_hash(folder/"scaler.pkl"),"Scaler changed")
        for name,sha in payload["selected_hashes"].items():
            require(file_hash(folder/name)==sha,"Frozen artifact mismatch")
        groups=read_json(folder/"mechanism.json")["groups"]
        require(groups[0]["n"]==sum(g["n"] for g in groups[1:])==stats["validation"]["eligible_samples"]
                and set(groups[0]["scores"])=={"vmi","gate_off","vmi_no_reliability","concat_two_view"},
                "Missing paired diagnostics")
        log("development_diagnostic",freeze=frozen["sha256"],mean_gate=groups[0]["mean_gate"],
            flips=groups[0]["flip_fraction"],total_variation=groups[0]["mean_total_variation"],
            delta_f1=groups[0]["delta_macro_f1"],delta_nll=groups[0]["delta_nll"],
            decision="Retain prespecified settings regardless of effect direction or size")
    return origin["data_hash"]


def confirm_inputs():
    require(source_hash()==SOURCE and file_hash(ROOT/"vmi_local.ipynb")==NOTEBOOK,"Code changed")
    first,second=(read_json(PILOT/name) for name in ("first.json","second.json"))
    require(second["unchanged_on_resume"] and first["reconciled"] and second["reconciled"]
            and first["source"]==second["source"] and first["source"]["source_hash"]==SOURCE
            and not first["synthetic"] and not second["synthetic"],"Pilot verification required")
    cache=Path("data_cache/alpaca_sip_15min")
    (RUN/cache).mkdir(parents=True,exist_ok=True)
    for file,sha in read_json(PILOT/"provenance.json")["input_hashes"].items():
        require(file in {f"{s}_{y}.csv" for s in ["SPY","QQQ"] for y in range(2018,2025)},
                "Unexpected pilot slice")
        src=PILOT/cache/file
        dst=RUN/cache/file
        if not dst.exists():
            require(file_hash(src)==sha,"Pilot data changed")
            shutil.copy2(src,dst)
        require(file_hash(dst)==sha,"Inconsistent pilot cache")
    if (RUN/"provenance.json").exists():
        for file,sha in read_json(RUN/"provenance.json")["input_hashes"].items():
            require(file_hash(RUN/cache/file)==sha,"Market cache changed")


def main(include_final):
    os.chdir(ROOT)
    STATE.mkdir(exist_ok=True)
    for stage,fold in [("development",None),("development",2022),("development",2023),
                       ("development",2024)]+([("final",None)] if include_final else []):
        confirm_inputs()
        key=str(fold or stage)
        marker=STATE/(key+".json")
        folder=RUN/"historical"/key if fold else RUN/key
        if stage=="final":
            audit=verify_before_final(RUN,SOURCE)
            require(sum(map(len,audit["folds"].values()))==36,"Incomplete historical verification")
            log("checked_before_final",freeze=audit["freeze"],reports=36)
        if not marker.exists():
            require(stage!="development" or fold or not (RUN/"historical").exists(),
                    "Do not rewrite a freeze used for historical folds")
            log("start",stage=key)
            execute(stage,fold)
        else:
            record=read_json(marker)
            require(record["source"]==SOURCE and record["notebook"]==NOTEBOOK,"Stale checkpoint")
        if stage=="development":
            data=verify_fit(folder,fold)
        else:
            data=audit["data_hash"]
            verify_history(folder)
            require(len(read_table(folder/"summary.csv"))==162,"Final matrix incomplete")
        if not marker.exists():
            write_json(marker,log("completed",stage=key,data_hash=data))
    log("notebooks_complete",included_final=include_final)
    if include_final:
        from scripts.reconcile_study import reconcile
        reconcile()
        log("reconciled", standard=162, alternate=132)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-final",action="store_true",help="only after explicit final authorization")
    args=parser.parse_args()
    try:
        main(args.include_final)
    except BaseException as exc:
        log("failure",kind=type(exc).__name__)
        raise
