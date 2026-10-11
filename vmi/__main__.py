import argparse
import json
from .config import Config
from .runner import run, run_historical_fold

parser=argparse.ArgumentParser(description="VMI staged research; never live trading")
parser.add_argument("--config",default="")
parser.add_argument("--stage",choices=["smoke","pilot","development","final","export"],default=None)
parser.add_argument("--fold",type=int,default=None)
args=parser.parse_args()
cfg=Config(**json.load(open(args.config,encoding="utf-8"))) if args.config else Config()
if args.stage: cfg.stage=args.stage
print(json.dumps(run_historical_fold(cfg,args.fold) if args.fold else run(cfg),indent=2,default=str))
