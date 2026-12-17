"""Regenerate draft table/plot from returned evidence after numerical reconciliation.

This does not write conclusions or certify the scientific study. It rejects synthetic
or incomplete primary evidence. Preserve the returned source directory unchanged.
"""
from pathlib import Path
import argparse
import json
import sys
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from vmi.evaluation import metrics
from vmi.config import digest
from vmi.reconciliation import reconcile_predictions

def integrate(evidence):
    root=Path(evidence)
    provenance=json.loads((root/"provenance.json").read_text())
    if provenance.get("synthetic") or provenance.get("provider")=="synthetic": raise ValueError("Synthetic evidence is not manuscript evidence")
    frozen=json.loads((root/"development"/"frozen.json").read_text())
    if digest(frozen["payload"])!=frozen["sha256"]: raise ValueError("Freeze digest mismatch")
    summary=pd.read_csv(root/"final"/"summary.csv")
    if summary.duplicated(["model","seed","split"]).any(): raise ValueError("Duplicate model/seed/split summary rows")
    config=frozen["payload"]["config"]
    expected=set(config["models"]+[f"vmi_{a}" for a in config["ablations"]]+["majority"])
    combinations={(name,seed,split) for name in expected for seed in config["seeds"] for split in ["test","transfer"]}
    if set(summary[["model","seed","split"]].itertuples(index=False,name=None))!=combinations:
        raise ValueError("Final comparison matrix is incomplete or differs from the frozen protocol")
    if not (root/"final"/"primary_comparisons.json").is_file(): raise ValueError("Missing dependence-aware primary comparisons")
    for year in frozen["payload"].get("historical_folds_required",[]):
        if not (root/"historical"/str(year)/"choices.json").is_file(): raise ValueError(f"Required historical fold {year} is missing")
    for row in summary.itertuples():
        predictions=pd.read_csv(root/"final"/row.model/f"seed{row.seed}"/row.split/"predictions.csv")
        reconcile_predictions(predictions,pd.read_csv(root/"final"/f"{row.split}_manifest.csv"))
        if predictions.duplicated(["symbol","timestamp"]).any(): raise ValueError("Duplicate prediction keys")
        measured=metrics(predictions.y,predictions[["p_down","p_flat","p_up"]].to_numpy())
        for field in ["macro_f1","mcc","ece"]:
            if not np.isclose(getattr(row,field),measured[field],atol=1e-8): raise ValueError(f"{row.model} {field} does not reconcile")
    for model in ["vmi"]+frozen["payload"]["comparators"]:
        actual=set(summary.loc[(summary.model==model)&(summary.split=="test"),"seed"])
        if actual!=set(frozen["payload"]["config"]["seeds"]): raise ValueError(f"Incomplete seeds for {model}")
    table=summary[summary.split=="test"].groupby("model")[["macro_f1","mcc"]].agg(["mean","std"])
    generated=ROOT/"paper"/"generated"; generated.mkdir(exist_ok=True)
    lines=[r"\begin{table}[t]",r"\caption{Measured 2025 in-domain results. Mean and seed standard deviation; dependence-aware comparison intervals are reported separately.}\label{tab:comparison}",
        r"\centering\small\begin{tabular}{@{}lll@{}}\toprule",r"Method & Macro-F1 & MCC\\\midrule"]
    for name,row in table.iterrows():
        label=name.replace("_",r"\_")
        values=[f"${row[(field,'mean')]:.4f} \\pm {row[(field,'std')]:.4f}$" for field in ["macro_f1","mcc"]]
        lines.append(label+" & "+" & ".join(values)+r"\\")
    lines += [r"\bottomrule\end{tabular}",r"\end{table}"]
    (generated/"measured_comparison.tex").write_text("\n".join(lines),encoding="utf-8")
    table.to_csv(generated/"measured_comparison_source.csv")
    fig,ax=plt.subplots(figsize=(9,7))
    order=table[("macro_f1","mean")].sort_values().index
    ax.barh(order,table.loc[order,("macro_f1","mean")],xerr=table.loc[order,("macro_f1","std")],color="#2a628a")
    ax.set_xlim(left=0); ax.set_xlabel("Macro-F1; error bars are seed SD, not confidence intervals")
    ax.set_title("2025 primary instrument set — reconciled executed predictions")
    fig.tight_layout(); fig.savefig(generated/"measured_comparison.pdf");fig.savefig(generated/"measured_comparison.svg")
    plt.close(fig)
    (generated/"integration_status.json").write_text(json.dumps(dict(status="values reconciled; scientific review still required",
        freeze_sha256=frozen["sha256"],rows=len(summary),source=str(root)),indent=2),encoding="utf-8")
    print("Reconciled table generated. Review protocol, statistics, failures and all claims before manuscript integration.")

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("evidence_directory");args=parser.parse_args()
    integrate(args.evidence_directory)
