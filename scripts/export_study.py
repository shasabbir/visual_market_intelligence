"""Publish allowlisted workstation evidence and a post-run calendar breakdown."""
from pathlib import Path
import json
import re
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.report_study import RUN, OUT
from vmi.data import file_hash, read_table
from vmi.verification import PROBS, read_json, require
from vmi.evaluation import metrics


def portable(text):
    # Includes JSON encoded inside notebook streams.
    for prefix in (str(ROOT).replace("\\", "\\\\"), str(ROOT), ROOT.as_posix()):
        text = text.replace(prefix, ".")
    require(not re.search(r"\b[a-zA-Z]:[\\/]", text), "Unexpected machine path")
    return text


def export_notebooks():
    folder = OUT / "notebooks"
    folder.mkdir(exist_ok=True)
    for item in read_json(OUT / "execution.json")["notebooks"]:
        name = item["directory"]
        path = ROOT / "outputs/notebooks" / name / "executed.ipynb"
        require(file_hash(path) == item["executed_sha256"], "Notebook changed")
        notebook = read_json(path)
        for cell in notebook["cells"]:
            for output in cell.get("outputs", []):
                require(output["output_type"] in ("stream", "display_data"), "Review output manually")
                if output["output_type"] == "stream":
                    output["text"] = [portable(line) for line in output["text"]]
                else:
                    require("macro_f1" in str(output["data"]["text/plain"]), "Unexpected display")
        data = portable(json.dumps(notebook, indent=1, ensure_ascii=False))
        (folder / (name + ".ipynb")).write_text(data + "\n", encoding="utf-8")


def export_runs():
    config = read_json(RUN / "development/frozen.json")["payload"]["config"]
    for key in ("output_dir", "freeze_path"):
        config[key] = Path(config[key]).relative_to(ROOT).as_posix()
    (OUT / "settings.json").write_text(portable(json.dumps(config, indent=2)) + "\n", encoding="utf-8")
    history = []
    for trial in read_table(OUT / "resources.csv").itertuples():
        job = RUN / trial.stage / trial.trial
        spec = read_json(job / "spec.json")
        for row in read_json(job / "history.json"):
            history.append(dict(stage=trial.stage, trial=trial.trial, model=trial.model, seed=trial.seed,
                                learning_rate=spec["learning_rate"], dropout=spec["dropout"], **row))
    require(len(history) == 1819, "Missing epochs")
    pd.json_normalize(history).to_csv(OUT / "epochs.csv", index=False)
    with (OUT / "reports.jsonl").open("w", encoding="utf-8") as stream:
        for row in read_table(OUT / "historical.csv").itertuples():
            path = RUN / "historical" / str(row.year) / row.model / "test/metrics.json"
            record = dict(year=row.year, model=row.model, seed=17, split="test", style="standard",
                          report=read_json(path), metrics_sha256=file_hash(path),
                          predictions_sha256=file_hash(path.parent / "predictions.csv"))
            stream.write(portable(json.dumps(record, allow_nan=False)) + "\n")
        for row in read_table(OUT / "model_metrics.csv").itertuples():
            suffix = "" if row.style == "standard" else "_heldout_style"
            path = RUN / "final" / row.model / f"seed{row.seed}" / (row.split + suffix) / "metrics.json"
            require(file_hash(path) == row.metrics_sha256, "Changed report")
            record = dict(year=2025, model=row.model, seed=row.seed, split=row.split, style=row.style,
                          report=read_json(path), metrics_sha256=row.metrics_sha256,
                          predictions_sha256=row.predictions_sha256)
            stream.write(portable(json.dumps(record, allow_nan=False)) + "\n")


def calendar_report():
    calendar = read_table(OUT / "calendar.csv")
    require(calendar.session.is_unique and calendar.event.value_counts().to_dict() == {"CPI":11, "FOMC":8},
            "Unexpected calendar")
    events = calendar.set_index("session").event
    scores = []
    for row in read_table(OUT / "model_metrics.csv").itertuples():
        if row.style != "standard" or row.model not in ("vmi", "concat", "lstm"):
            continue
        path = RUN / "final" / row.model / f"seed{row.seed}" / row.split / "predictions.csv"
        require(file_hash(path) == row.predictions_sha256, "Changed predictions")
        frame = read_table(path)
        # The first release precedes the 319-bar warm-up. Never backfill earlier history.
        require(set(events.index) - set(frame.session) == {"2025-01-15"}
                and frame.session.min() == "2025-01-22" and len(frame) == row.n, "Calendar mismatch")
        for label, group in frame.groupby(frame.session.map(events).fillna("Other")):
            stats = metrics(group.y, group[PROBS].to_numpy())
            scores.append(dict(model=row.model, seed=row.seed, split=row.split, session_type=label,
                               sessions=group.session.nunique(), n=len(group),
                               macro_f1=stats["macro_f1"], nll=stats["nll"], mcc=stats["mcc"]))
    require(len(scores) == 54, "Incomplete calendar breakdown")
    pd.DataFrame(scores).to_csv(OUT / "event_scores.csv", index=False)


if __name__ == "__main__":
    export_runs()
    export_notebooks()
    calendar_report()
