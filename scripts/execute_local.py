"""Run one local VMI notebook stage, retaining each execution even on failure."""
import argparse
import ctypes
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "outputs/workstation_study"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def execute(stage, fold=None):
    if fold and stage != "development":
        raise ValueError("A fold requires development")
    os.chdir(ROOT)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    folder = ROOT / "outputs/notebooks" / f"{stamp}_{fold or stage}"
    folder.mkdir(parents=True)
    source = ROOT / "vmi_local.ipynb"
    nb = nbformat.read(source, as_version=4)
    cfg = dict(STAGE=stage, HISTORICAL_FOLD=fold)
    if stage in ("pilot", "development", "final"):
        cfg["ALPACA_LICENSE_NOTE"] = (
            "User-authorized private historical SIP research with account credentials. "
            "Keep bars, price-bearing predictions and derived datasets private. No live trading."
        )
    for key, value in cfg.items():
        nb.cells[1].source, n = re.subn(rf"(?m)^{key} = .*", f"{key} = {value!r}", nb.cells[1].source)
        if n != 1:
            raise ValueError(f"Expected one setting for {key}")
    if 'RUN_DIR = "outputs/workstation_study"' not in nb.cells[1].source:
        raise ValueError("Run directory differs from plan")
    target = folder / "executed.ipynb"
    run = RUN.with_name(RUN.name+"_"+stage) if stage in ("smoke", "pilot") else RUN
    info = dict(stage=stage, fold=fold, started_utc=stamp, kernel="vmi-gpu",
                notebook_sha256=sha(source), settings=nb.cells[1].source, run=str(run.relative_to(ROOT)),
                status="running", executed=str(target.relative_to(ROOT)))
    packages = {p.name:sha(p) for p in sorted((ROOT/"vmi").glob("*.py"))}
    info["source_hash"] = hashlib.sha256(json.dumps(packages,sort_keys=True).encode()).hexdigest()
    # A separately verified operational adapter, identified in each executed
    # notebook and run record. The original package and freeze stay unchanged.
    if fold in (2023,2024) or stage=="final":
        adapter=ROOT/"scripts/xgb_batches.py"
        evidence=ROOT/"results/market_study/xgb_equivalence.json"
        binding=json.loads(evidence.read_text(encoding="utf8"))
        if binding["base"]!=info["source_hash"] or sha(adapter)!=binding["adapter"] or not binding["identical"]:
            raise ValueError("The batched transform must pass the 2022 replay before use")
        info["xgb_batch_equivalence"]=binding
        shutil.copy2(adapter,folder/adapter.name)
        shutil.copy2(evidence,folder/evidence.name)
        nb.cells[3].source += (
            "\n# Operational scaling change after Windows native access violations.\n"
            "from scripts.xgb_batches import enable as enable_checked_batching\n"
            "enable_checked_batching(root / 'results/market_study/xgb_equivalence.json')\n"
        )
    shutil.copytree(ROOT/"vmi", folder/"vmi",ignore=shutil.ignore_patterns("__pycache__"))
    started = time.perf_counter()

    def save(**kwargs):
        info["elapsed_seconds"] = time.perf_counter()-started
        info["updated_utc"] = datetime.now(timezone.utc).isoformat()
        if "cell_index" in kwargs:
            info["last_cell"] = kwargs["cell_index"]
        nbformat.write(nb,folder/"saving.ipynb")
        os.replace(folder/"saving.ipynb",target)
        (folder/"run.json").write_text(json.dumps(info,indent=2),encoding="utf-8")
        print(info["status"],info.get("last_cell"),round(info["elapsed_seconds"],1),target,flush=True)

    save()
    if os.name == "nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        client = NotebookClient(nb, kernel_name="vmi-gpu", timeout=None, startup_timeout=180,
                                on_cell_executed=save, resources={"metadata":{"path":str(ROOT)}})
        client.execute()
        info["status"]="completed"
    except BaseException as exc:
        info.update(status="failed",failure_type=type(exc).__name__)
        raise
    finally:
        if os.name == "nt":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        for item in ["provenance.json","data_quality.json","development/frozen.json",
                     "pilot/pilot.json","pilot/binding.json","smoke/smoke.json","smoke/cuda_check.json"]:
            if (run/item).exists():
                shutil.copy2(run/item,folder/Path(item).name)
        save()


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["smoke","pilot","development","final","export"])
    parser.add_argument("--fold",type=int,choices=[2022,2023,2024])
    args=parser.parse_args()
    execute(args.stage, args.fold)
