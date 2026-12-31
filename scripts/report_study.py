"""Additional descriptive summaries from the reconciled workstation run. No fitting."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import softmax

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vmi.data import file_hash, read_table
from vmi.evaluation import metrics
from vmi.verification import PROBS, require, read_json

OUT = ROOT / "results/market_study"
RUN = ROOT / "outputs/workstation_study"


def gate_report():
    panels = pd.read_csv(OUT / "model_metrics.csv").query("model == 'vmi'")
    decisions = pd.read_csv(OUT / "decisions.csv").query("model == 'vmi'").set_index("seed")
    rows = []
    for panel in panels.itertuples():
        suffix = "" if panel.style == "standard" else "_heldout_style"
        path = RUN / "final/vmi" / f"seed{panel.seed}" / (panel.split + suffix) / "predictions.csv"
        require(file_hash(path) == panel.predictions_sha256, "Panel changed since reconciliation")
        frame = read_table(path)
        y = frame.y.to_numpy(int)
        on = frame[PROBS].to_numpy()
        temperature = decisions.loc[panel.seed, "temperature"]

        def probabilities(prefix):
            columns = [prefix + "logit_" + c for c in ("down", "flat", "up")]
            # The notebook serializes float32 logits using their round-trip decimals.
            logits = frame[columns].to_numpy(np.float32).astype(float)
            return softmax(logits / temperature, axis=1)

        np.testing.assert_allclose(on, probabilities(""), atol=1e-10, rtol=1e-9)
        off = probabilities("gate_off_")
        require(np.isfinite(off).all(), "Invalid counterfactual")
        a, b = on.argmax(1), off.argmax(1)
        correct, baseline = a == y, b == y
        row = dict(seed=panel.seed, split=panel.split, style=panel.style, n=len(frame),
                   flips=int((a != b).sum()), corrected=int((correct & ~baseline).sum()),
                   harmed=int((~correct & baseline).sum()),
                   mean_tv=float(np.abs(on - off).sum(1).mean() / 2))
        scores = metrics(y, off)
        for key in ("macro_f1", "nll", "brier", "accuracy"):
            row["off_" + key] = scores[key]
            row["delta_" + key] = getattr(panel, key) - scores[key]
        rows.append(row)
    table = pd.DataFrame(rows)
    require(len(table) == 12 and table.n.eq(49560).all(), "Missing intervention")
    table.to_csv(OUT / "exploratory_gate.csv", index=False)


def evidence():
    """Preserve interruptions faithfully without changing the original notebook records."""
    notes = {
        "20261230T041723682501Z_2023": "interrupted by reboot",
        "20261230T195430590620Z_final": "paused by user then rebooted",
    }
    records = []
    for path in sorted((ROOT / "outputs/notebooks").glob("*/run.json")):
        run = read_json(path)
        if run["started_utc"] < "20261229T120218690338Z":
            continue
        name = path.parent.name
        status = notes.get(name, run["status"])
        item = {k: run.get(k) for k in ("started_utc", "kernel", "stage", "fold",
                "source_hash", "notebook_sha256", "xgb_batch_equivalence")}
        item.update(directory=name, status=status, run_sha256=file_hash(path),
                    executed_sha256=file_hash(path.parent / "executed.ipynb"),
                    elapsed_seconds=run["elapsed_seconds"] if name not in notes else None)
        records.append(item)
    evidence = dict(notebooks=records, reconciled=read_json(ROOT / "outputs/workstation_progress/latest.json"),
                    environment=read_json(RUN / "final/vmi/seed17/runtime.json")["environment"],
                    snapshot=read_json(ROOT / "outputs/recovery/status.json"),
                    cache_hashes=read_json(RUN / "provenance.json")["input_hashes"])
    require(evidence["reconciled"]["action"] == "reconciled", "Reconcile the full run first")
    (OUT / "execution.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    gate_report()
    evidence()
