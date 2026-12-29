"""Read-only progress summary for the local run. Never prints access details or rows."""
from datetime import datetime, timezone
import json
from pathlib import Path
import time

OUT=Path(__file__).resolve().parents[1]/"outputs"
RUN=OUT/"workstation_study"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def report():
    event=read(OUT/"workstation_progress/latest.json")
    summary=dict(time=datetime.now(timezone.utc).isoformat(),action=event["action"],stage=event.get("stage"),
                 slices=len(list((RUN/"data_cache/alpaca_sip_15min").glob("*.csv"))))
    trials=[]
    for h in RUN.rglob("history.json"):
        job=h.parent
        history=read(h)
        if history:
            trials.append((h.stat().st_mtime,job,history))
    summary.update(epochs=sum(len(history) for _,_,history in trials),
        completed_neural_fits=sum((job/"runtime.json").is_file() for _,job,_ in trials),
        xgb_grid_files=len(list(RUN.rglob("depth*.json"))),
        saved_heldout_panels=len(list(RUN.rglob("test/metrics.json"))))
    if trials:
        stamp,job,history=max(trials,key=lambda r:r[0])
        epoch=history[-1]
        summary.update(latest=str(job.relative_to(RUN)),epoch=epoch["epoch"],seconds_since_save=int(time.time()-stamp),
            seconds=round(epoch["epoch_seconds_including_validation"],2),examples=epoch["processed_training_samples"],
            finite_updates=epoch["finite_gradient_updates"],amp_skips=epoch["amp_overflow_updates"])
    return summary


if __name__=="__main__":
    print(json.dumps(report()))
