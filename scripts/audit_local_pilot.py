"""Reconcile the pilot, summarize resources and compare a rerun to its saved snapshot.

Pass a pilot or engineering subdirectory and an output JSON. Never copies row-level data.
"""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vmi.artifacts import write_json, frame_digest
from vmi.config import Config, digest
from vmi.data import file_hash
from vmi.runner import source_hash
from vmi.verification import check_predictions, read_json, read_table, require


def audit(folder, destination, baseline=None):
    folder = Path(folder)
    report = read_json(folder/"pilot.json")
    cfg = Config(**read_json(folder/"config.json"))
    binding = read_json(folder/"binding.json")
    require(report["status"] == "passed" and not report["failed"], "Incomplete pilot")
    require(report["synthetic"] == binding["synthetic"], "Synthetic flag mismatch")
    require(binding["origin"]["source_hash"] == source_hash(), "Incompatible source")
    require(cfg.scientific_dict() == binding["config"], "Incompatible settings")
    require(cfg.symbols == ["SPY","QQQ"] and cfg.max_samples == 256 and cfg.epochs == 2,
            "Different pilot size or instruments")
    expected = set(Config().models + ["vmi_"+a for a in Config().ablations])
    require(expected == set(report["jobs"]), "Unexpected job matrix")
    manifests = {}
    for name in ("train","validation","calibration","policy"):
        table = read_table(folder/f"{name}_manifest.csv")
        require(frame_digest(table) == binding["manifests"][name], f"{name} manifest mismatch")
        require(len(table) == 256 and set(table.symbol) == set(cfg.symbols), f"{name} coverage")
        require(table.session.max() < "2025-01-01", "Pilot dates outside protocol")
        manifests[name] = table

    performance = {}
    fingerprints = {}
    for model in sorted(expected):
        job = folder/model
        decision = read_json(job/"decision.json")
        require(report["jobs"][model]["status"] == "passed", f"Incomplete job {model}")
        if model not in ("ensemble","xgboost"):
            runtime = read_json(job/"runtime.json")
            history = read_json(job/"history.json")
            require(runtime["environment"]["gpu"] and runtime["peak_gpu_bytes"], "CUDA required")
            require(len(history)==2 and all(e["finite_gradient_updates"]>0 and
                    e["processed_training_samples"]==256 for e in history), "Invalid optimizer history")
            performance[model] = dict(parameters=runtime["parameters"],peak_gpu_bytes=runtime["peak_gpu_bytes"],
                updates=sum(e["finite_gradient_updates"] for e in history),
                skipped=sum(e["amp_overflow_updates"] for e in history),
                training_and_validation_seconds=sum(e["epoch_seconds_including_validation"] for e in history))
        splits = ["validation","calibration","policy"]
        if model not in ("numeric_transformer","numeric_wide","lstm","xgboost"):
            splits.append("validation_heldout_style")
        for split in splits:
            manifest = manifests[split.removesuffix("_heldout_style")]
            info = check_predictions(job/split,manifest,17,decision if split=="policy" else {"threshold":None},
                                     cfg,cfg.symbols)
            fingerprints[model+"/"+split] = info["predictions_sha256"]
    paths = list(folder.glob("*/*.pt"))+list((folder/"xgboost").glob("depth*.json"))+[folder/"xgboost/model.json"]
    weights = {p.relative_to(folder).as_posix():dict(sha256=file_hash(p),mtime_ns=p.stat().st_mtime_ns) for p in paths}
    require(len(weights)==53 and len(fingerprints)==100, "Missing artifacts")
    result = dict(synthetic=report["synthetic"],research_results=False,source=binding["origin"],
        manifest_hashes=binding["manifests"],config_sha256=digest(binding["config"]),jobs=len(expected),
        elapsed_seconds=report["elapsed_seconds"],environment=read_json(folder/"environment.json"),
        neural_models=performance,peak_gpu_bytes=max(m["peak_gpu_bytes"] for m in performance.values()),
        finite_updates=sum(m["updates"] for m in performance.values()),amp_skips=sum(m["skipped"] for m in performance.values()),
        weights=weights,predictions=fingerprints,reconciled=True)
    if baseline:
        first = read_json(baseline)
        for field in ["synthetic","source","manifest_hashes","config_sha256","weights","predictions"]:
            require(result[field]==first[field], f"Recovery changed {field}")
        result["unchanged_on_resume"]=True
    write_json(destination,result)
    print(f"Reconciled {len(expected)} jobs, {len(weights)} weights, {len(fingerprints)} predictions.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("destination",type=Path)
    parser.add_argument("--baseline",type=Path)
    args=parser.parse_args()
    audit(args.folder,args.destination,args.baseline)
