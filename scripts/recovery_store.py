"""Private, incremental power-loss snapshots. Does not import or change the training package."""
from contextlib import contextmanager
from datetime import datetime, timezone
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
import zipfile

import psutil

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"outputs"
STORE=OUT/"recovery"
TREES=("workstation_study","workstation_study_pilot","workstation_progress","notebooks")
SUFFIXES={".pt",".pkl",".json",".csv",".ipynb",".py"}
BLOCK=1024*1024


@contextmanager
def shared(path):
    """Allow the training process to replace a checkpoint while it is being backed up."""
    if os.name=="nt":
        import ctypes,msvcrt
        from ctypes import wintypes
        create=ctypes.WinDLL("kernel32",use_last_error=True).CreateFileW
        create.argtypes=[wintypes.LPCWSTR,wintypes.DWORD,wintypes.DWORD,ctypes.c_void_p,
                         wintypes.DWORD,wintypes.DWORD,wintypes.HANDLE]
        create.restype=wintypes.HANDLE
        handle=create(str(path),0x80000000,7,None,3,0x80,None)
        if handle==ctypes.c_void_p(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        f=os.fdopen(msvcrt.open_osfhandle(handle,os.O_RDONLY|os.O_BINARY),"rb")
    else:
        f=path.open("rb")
    with f:
        yield f


def sha(path):
    with shared(path) as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def fingerprint(path):
    st=path.stat()
    return [st.st_size,st.st_mtime_ns]


def blob(key):
    if len(key)!=64 or set(key)-set("abcdef0123456789"):
        raise ValueError("Invalid recovery digest")
    return STORE/"objects"/key[:2]/key


def preserve(path,stamp):
    h=hashlib.sha256()
    with tempfile.NamedTemporaryFile(dir=STORE,delete=False) as target:
        tmp=Path(target.name)
        try:
            with shared(path) as source:
                while data:=source.read(BLOCK):
                    h.update(data)
                    target.write(data)
            target.flush()
            os.fsync(target.fileno())
        except BaseException:
            target.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        key=h.hexdigest()
        dest=blob(key)
        if fingerprint(path)!=stamp or tmp.stat().st_size!=stamp[0]:
            raise OSError("Changed during snapshot")
        if path.suffix in (".json",".ipynb"):
            json.loads(tmp.read_bytes())
        if path.suffix==".pt":
            with zipfile.ZipFile(tmp) as archive:
                if archive.testzip() is not None:
                    raise ValueError("Bad checkpoint CRC")
        if not dest.exists():
            dest.parent.mkdir(parents=True,exist_ok=True)
            if sha(tmp)!=key:
                raise ValueError("Backup copy mismatch")
            os.replace(tmp,dest)
        return key
    finally:
        tmp.unlink(missing_ok=True)


def write(path,value):
    tmp=path.with_suffix(".writing")
    with tmp.open("w",encoding="utf8") as f:
        json.dump(value,f,sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp,path)


def files():
    for name in TREES:
        for path in (OUT/name).rglob("*"):
            if path.name.startswith(".") or path.name=="saving.ipynb" or path.suffix not in SUFFIXES:
                continue
            if path.is_file() and not path.is_symlink() and OUT in path.resolve().parents:
                yield path


def last_snapshot():
    for path in sorted((STORE/"index").glob("*.json"),reverse=True):
        try:
            record=json.loads(path.read_bytes())
            if record["files"] and not record["errors"]:
                return record
        except (ValueError,KeyError,OSError):
            continue
    return {"files":{}}


def snapshot():
    (STORE/"index").mkdir(parents=True,exist_ok=True)
    prior=last_snapshot()["files"]
    current={}
    errors=[]
    for path in files():
        relative=path.relative_to(OUT).as_posix()
        try:
            stat=fingerprint(path)
            previous=prior.get(relative,{})
            if previous.get("stamp")==stat and blob(previous["sha"]).is_file():
                current[relative]=previous
            else:
                current[relative]=dict(stamp=stat,sha=preserve(path,stat))
        except (OSError,ValueError,zipfile.BadZipFile) as e:
            errors.append([relative,type(e).__name__])
    now=datetime.now(timezone.utc)
    info=dict(utc=now.isoformat(),files=len(current),errors=errors,
              checkpoints=sum(p.endswith("/last.pt") for p in current),
              size_bytes=sum(item["stamp"][0] for item in current.values()))
    if current and not errors and current!=prior:
        write(STORE/"index"/(now.strftime("%Y%m%dT%H%M%S%fZ")+".json"),dict(info,files=current))
        print(info,flush=True)
    write(STORE/"status.json",info)
    return info


def restore_missing(snapshot):
    """Restore only absent outputs. Preserve newer checkpoints and every existing artifact."""
    restored=[]
    for relative,item in snapshot["files"].items():
        path=(OUT/relative).resolve()
        if OUT not in path.parents or path.relative_to(OUT).parts[0] not in TREES or path.suffix not in SUFFIXES:
            raise ValueError("Unsafe recovery destination")
        if path.exists():
            continue
        source=blob(item["sha"])
        if sha(source)!=item["sha"]:
            raise ValueError(f"Damaged backup for {relative}")
        path.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
            tmp=Path(f.name)
            with source.open("rb") as stream:
                shutil.copyfileobj(stream,f)
            f.flush()
            os.fsync(f.fileno())
        try:
            if sha(tmp)!=item["sha"]:
                raise ValueError("Restore checksum mismatch")
            os.link(tmp,path)
            restored.append(relative)
        finally:
            tmp.unlink(missing_ok=True)
    return restored


def verify(snapshot):
    checked=set()
    if not snapshot["files"]:
        raise ValueError("No completed backup")
    for info in snapshot["files"].values():
        key=info["sha"]
        if key not in checked and sha(blob(key))!=key:
            raise ValueError(f"Damaged backup {key}")
        checked.add(key)
    print(f"Verified {len(checked)} unique objects for {len(snapshot['files'])} files",flush=True)


def watch(pid):
    proc=psutil.Process(pid)
    while proc.is_running():
        try:
            snapshot()
        except OSError as err:
            print("Snapshot error:",type(err).__name__,flush=True)
        time.sleep(15)
    snapshot()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group()
    group.add_argument("--watch",type=int,metavar="PID")
    group.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    if args.watch:
        watch(args.watch)
    elif args.verify:
        verify(last_snapshot())
    else:
        snapshot()
