"""Run local pilots only. Locked final evaluation has no entry point here."""
from pathlib import Path
from dataclasses import replace
import argparse
import json
import re
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from vmi.config import Config
from vmi.runner import source_hash,run,export_evidence
from vmi.pilot import engineering_partitions,run_pilot_matrix
from vmi.artifacts import write_json

def read_alpaca_env(path):
    """Read two credentials as data; never execute or print the environment file."""
    values={}
    for number,line in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(),1):
        stripped=line.strip()
        if not stripped or stripped.startswith("#"): continue
        match=re.fullmatch(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)",stripped)
        if not match: raise ValueError(f"Malformed .env line {number}")
        key,value=match.groups()
        if len(value)>=2 and value[0]==value[-1] and value[0] in "\"'": value=value[1:-1]
        values[key]=value
    required=["ALPACA_API_KEY","ALPACA_SECRET_KEY"]
    if any(not values.get(key,"").strip() for key in required):
        raise ValueError(".env must contain non-empty ALPACA_API_KEY and ALPACA_SECRET_KEY")
    return tuple(values[key].strip() for key in required)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic-engineering",action="store_true",help="Explicit fixture run; never market-study evidence")
    parser.add_argument("--data-path",default="")
    parser.add_argument("--metadata-path",default="")
    parser.add_argument("--alpaca-env",default="",help="Local .env path; credentials stay in memory and are never copied")
    parser.add_argument("--license-note",default="",help="Truthful description of the account's permitted research use")
    parser.add_argument("--output",default="outputs/local_pilot_20261027")
    parser.add_argument("--samples",type=int,default=128)
    parser.add_argument("--epochs",type=int,default=2)
    args=parser.parse_args()
    if args.alpaca_env and (args.data_path or args.metadata_path):
        parser.error("Choose either --alpaca-env or uploaded data paths, not both")
    source="alpaca" if args.alpaca_env else "upload"
    cfg=Config(stage="pilot",data_source=source,output_dir=args.output,symbols=["SPY","QQQ"],transfer_symbols=[],
        data_path=args.data_path,metadata_path=args.metadata_path,max_samples=args.samples,epochs=args.epochs)
    if not 1<=args.epochs<=2: parser.error("Pilot epochs must be one or two; do not start development here")
    if args.synthetic_engineering:
        cfg=replace(cfg,render_cache_samples=max(64,args.samples))
        identity=dict(source_hash=source_hash(),synthetic=True,protocol="engineering-fixture-v2",
            task="separate synthetic years; not the final research split")
        write_json(Path(args.output)/"provenance.json",dict(synthetic=True,provider="synthetic",research_results=False))
        result=run_pilot_matrix(engineering_partitions(cfg),cfg,Path(args.output)/"engineering",identity,synthetic=True)
        result["archive"]=export_evidence(args.output)
    else:
        if args.alpaca_env:
            if not args.license_note.strip(): parser.error("--license-note is required for Alpaca access")
            result=run(cfg,read_alpaca_env(args.alpaca_env),args.license_note)
        elif not args.data_path or not args.metadata_path:
            result=dict(status="blocked",reason="Real SPY/QQQ SIP bars and provenance JSON not provided",
                market_pilot_executed=False,final_test_executed=False)
            write_json(Path(args.output)/"market_pilot_status.json",result)
        else: result=run(cfg)
    print(json.dumps(result,indent=2))
    if result["status"]=="failed": raise SystemExit(1)

if __name__=="__main__":main()
