"""Repeat a completed synthetic pilot matrix and verify no weights are refitted."""
from pathlib import Path
import argparse
import json
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from vmi.config import Config
from vmi.pilot import engineering_partitions,run_pilot_matrix
from vmi.data import file_hash
from vmi.runner import source_hash,export_evidence
from vmi.artifacts import write_json

def main():
    parser=argparse.ArgumentParser(); parser.add_argument("folder")
    args=parser.parse_args(); folder=Path(args.folder)
    report=json.loads((folder/"pilot.json").read_text())
    if not report["synthetic"] or report["status"]!="passed": raise ValueError("A completed synthetic engineering matrix is required")
    cfg=Config(**json.loads((folder/"config.json").read_text()))
    binding=json.loads((folder/"binding.json").read_text())
    if binding["origin"]["source_hash"]!=source_hash(): raise ValueError("Source changed; do not reuse this pilot")
    weights=list(folder.rglob("*.pt"))+list((folder/"xgboost").glob("model.json"))+list((folder/"xgboost").glob("depth*.json"))
    predictions=list(folder.rglob("predictions.csv"))
    before={str(path.relative_to(folder)):file_hash(path) for path in weights+predictions}
    modification={str(path.relative_to(folder)):path.stat().st_mtime_ns for path in weights}
    first_elapsed=report["elapsed_seconds"]
    started=time.perf_counter()
    second=run_pilot_matrix(engineering_partitions(cfg),cfg,folder,binding["origin"],synthetic=True)
    elapsed=time.perf_counter()-started
    assert second["status"]=="passed"
    assert all(file_hash(folder/name)==sha for name,sha in before.items()),"Weights or deterministic predictions changed"
    assert all((folder/name).stat().st_mtime_ns==stamp for name,stamp in modification.items()),"A weight file was rewritten/refitted"
    result=dict(status="passed",synthetic=True,research_results=False,weight_files=len(weights),prediction_files=len(predictions),
        weights_unchanged=True,predictions_unchanged=True,weight_modification_times_unchanged=True,
        initial_matrix_elapsed_seconds=first_elapsed,resume_elapsed_seconds=elapsed,
        scope="completed-job recovery; partial-epoch equivalence is checked separately by pytest")
    write_json(folder/"recovery_verification.json",result)
    export_evidence(folder.parent)
    print(json.dumps(result,indent=2))

if __name__=="__main__":main()
