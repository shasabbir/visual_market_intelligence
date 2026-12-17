"""Bounded input discovery and pre-training checks; never choose a provider silently."""
from pathlib import Path
import csv
import json
from .data import OHLC, resolve_upload_files, validate_metadata


def discover_inputs(root="/kaggle/input", limit=25):
    """Show candidate paths only; do not open data or infer provenance from filenames."""
    folder=Path(root)
    candidates=[]
    if folder.is_dir():
        for path in sorted(folder.rglob("*")):
            if path.is_file() and path.suffix.lower() in [".csv",".parquet",".json"]:
                candidates.append(str(path))
                if len(candidates)>=limit: break
    return candidates


def check_inputs(cfg, historical_fold=None, license_note="", input_root="/kaggle/input"):
    """Validate local settings without reading all prices or fetching remote data."""
    if cfg.stage not in ["smoke","pilot","development","final","export"]:
        raise ValueError("STAGE must be smoke, pilot, development, final, or export")
    if historical_fold is not None:
        if cfg.stage!="development" or historical_fold not in [2022,2023,2024]:
            raise ValueError("For a historical fold, use STAGE='development' and HISTORICAL_FOLD=2022, 2023, or 2024")
    if cfg.stage in ["smoke","export"]:
        return dict(ready=True,stage=cfg.stage,source="synthetic fixture only" if cfg.stage=="smoke" else "saved output only")
    if cfg.data_source not in ["upload","alpaca"]:
        raise ValueError("DATA_SOURCE must be 'upload' or 'alpaca'; no provider substitution is permitted")
    if cfg.event_path and not Path(cfg.event_path).is_file():
        raise FileNotFoundError("EVENT_PATH does not exist; attach the official event CSV or leave this optional field empty")
    if cfg.stage=="final" and (not cfg.freeze_path or not Path(cfg.freeze_path).is_file()):
        raise FileNotFoundError("Final testing needs FREEZE_PATH pointing to the saved development/frozen.json; restore the full development outputs first")
    if cfg.data_source=="alpaca":
        if not license_note.strip():
            raise ValueError("Alpaca route: set ALPACA_LICENSE_NOTE to your actual permitted use, enable Kaggle Internet, and add ALPACA_API_KEY / ALPACA_SECRET_KEY as Kaggle Secrets. SIP access is required; no IEX fallback occurs")
        return dict(ready=True,stage=cfg.stage,source="Alpaca SIP",remote_access="not verified; checked at download")
    candidates=discover_inputs(input_root)
    hint=("\nAvailable candidate inputs (none selected automatically):\n"+"\n".join(candidates)) if candidates else "\nNo candidate CSV/Parquet/JSON inputs found. Attach your dataset using Kaggle Add Input."
    try:
        files=resolve_upload_files(cfg.data_path)
        if not str(cfg.metadata_path).strip():
            raise FileNotFoundError("METADATA_PATH is empty. Select the actual provider/provenance JSON alongside the bars")
        metadata_path=Path(cfg.metadata_path)
        if not metadata_path.is_file(): raise FileNotFoundError(f"METADATA_PATH does not exist: {metadata_path}")
        try:
            metadata=json.loads(metadata_path.read_text(encoding="utf-8-sig"))
        except json.JSONDecodeError as exc:
            raise ValueError("METADATA_PATH must contain valid JSON describing the actual provider and permissions") from exc
        validate_metadata(metadata)
        required={"symbol","timestamp",*OHLC,"volume"}
        for path in files:
            if path.suffix.lower()==".csv":
                with path.open(encoding="utf-8-sig",newline="") as stream:
                    columns=next(csv.reader(stream),[])
            else:
                import pyarrow.parquet as pq
                columns=pq.ParquetFile(path).schema_arrow.names
            missing=required-set(columns)
            if missing: raise ValueError(f"{path.name}: missing bar columns {sorted(missing)}. This is not a supported OHLCV input")
    except (FileNotFoundError,ValueError) as exc:
        raise type(exc)(str(exc)+hint+"\nSet DATA_PATH and METADATA_PATH in cell 1, then rerun from the top. For computation checks without real data, explicitly choose STAGE='smoke'. To download instead, explicitly choose DATA_SOURCE='alpaca' and configure its Secrets and permission note. No research run has started") from None
    return dict(ready=True,stage=cfg.stage,source="uploaded SIP bars",files=len(files),metadata=str(metadata_path),
        scope="paths, file headers, and declared provenance checked; full calendar/coverage/license review still required")
