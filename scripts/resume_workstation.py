"""Restart the authorized study after shutdown. Use only with this PC's trusted artifacts."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile

import psutil

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.recovery_store import OUT, last_snapshot, verify, restore_missing, sha


def check_idle():
    for proc in psutil.process_iter(["pid","name"]):
        if proc.pid==os.getpid() or "python" not in (proc.info["name"] or "").lower():
            continue
        try:
            cmd=[Path(token).name.lower() for token in proc.cmdline()]
            if any(part in cmd for part in ("continue_study.py","execute_local.py","ipykernel_launcher")):
                if Path(proc.cwd()).resolve()==ROOT:
                    raise RuntimeError("A study process or Jupyter kernel is already running. No second run started.")
        except (psutil.NoSuchProcess,psutil.AccessDenied):
            continue


def check_jobs(run):
    import torch
    from vmi.config import digest
    from vmi.artifacts import write_json
    for checkpoint in run.rglob("last.pt"):
        folder=checkpoint.parent
        spec=json.loads((folder/"spec.json").read_bytes())
        with zipfile.ZipFile(checkpoint) as z:
            if z.testzip() is not None:
                raise RuntimeError(f"Invalid checkpoint. Use a previous recovery index for {folder}")
        # These are the same trusted local optimizer states loaded by train_model.
        state=torch.load(checkpoint,map_location="cpu",weights_only=False)
        best=torch.load(folder/"best.pt",map_location="cpu",weights_only=True)
        if (digest(spec)!=state["spec_hash"] or best["spec_hash"]!=state["spec_hash"]
                or len(state["history"])!=state["epoch"]+1):
            raise RuntimeError(f"Inconsistent state in {folder}")
        path=folder/"history.json"
        if not path.exists() or json.loads(path.read_bytes())!=state["history"]:
            if path.exists():
                path.rename(path.with_name(f"history-interrupted-{time.time_ns()}.json"))
            write_json(path,state["history"])
    # Only regenerate reproducible transforms when a power loss damaged a memory map.
    for meta in (run/"data_cache/windows").glob("*/*.json"):
        array=meta.with_suffix(".npy")
        if array.is_file() and sha(array)!=json.loads(meta.read_bytes())["sha256"]:
            array.rename(array.with_suffix(f".interrupted-{time.time_ns()}"))


def main(include_final):
    os.chdir(ROOT)
    check_idle()
    record=last_snapshot()
    verify(record)
    from scripts.continue_study import RUN, confirm_inputs, main as continue_run, log
    restored=restore_missing(record)
    print(f"Restored {len(restored)} absent files",flush=True)
    confirm_inputs()
    check_jobs(RUN)
    stamp=time.time_ns()
    with (OUT/f"backup-{stamp}.log").open("wb") as stream:
        watcher=subprocess.Popen([sys.executable,"-u","scripts/recovery_store.py","--watch",str(os.getpid())],
            stdout=stream,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        time.sleep(1)
        if watcher.poll() is not None:
            raise RuntimeError("Backup watcher failed to start")
    try:
        continue_run(include_final)
    except BaseException as exc:
        log("failure",kind=type(exc).__name__)
        raise


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-final",action="store_true",help="user-authorized final only after full checks")
    args=parser.parse_args()
    main(args.include_final)
