"""Pre-specified, descriptive intervention on selection data only."""
from dataclasses import replace
import numpy as np
from scipy.special import softmax
from .artifacts import write_json
from .evaluation import metrics
from .reconciliation import reconcile_predictions
from .verification import read_table, read_json, PROBS


def paired_diagnostics(full, alternatives):
    """Use raw probabilities, avoiding calibration on a later time slice."""
    on = full[PROBS].to_numpy(float)
    cols = ["gate_off_logit_"+c for c in ("down","flat","up")]
    off = softmax(full[cols].to_numpy(float), axis=1)
    gate = full.gate_mean.to_numpy()
    y = full.y.to_numpy(int)
    if not (np.isfinite(off).all() and np.all((gate>=0)&(gate<=1))):
        raise ValueError("Nonfinite intervention or invalid gate")
    all_probs = {"vmi":on, "gate_off":off}
    for name, frame in alternatives.items():
        reconcile_predictions(frame, full)
        ordered = frame.set_index(["symbol","timestamp"]).loc[full.set_index(["symbol","timestamp"]).index]
        all_probs[name] = ordered[PROBS].to_numpy(float)
    edges = [0, .01, .05, .15, 1]
    groups = np.digitize(gate, edges[1:-1])
    results = []
    for i in [-1,0,1,2,3]:
        mask = np.ones(len(y),bool) if i == -1 else (groups == i)
        row = dict(band="all" if i == -1 else [edges[i], edges[i+1]], n=int(mask.sum()))
        if mask.any():
            a, b = on[mask], off[mask]
            row.update(mean_gate=float(gate[mask].mean()),
                       mean_total_variation=float(np.abs(a-b).sum(1).mean()/2),
                       flip_fraction=float((a.argmax(1)!=b.argmax(1)).mean()),
                       scores={})
            for name, probabilities in all_probs.items():
                scores=metrics(y[mask],probabilities[mask])
                row["scores"][name]={key:scores[key] for key in ("macro_f1","nll","brier")}
            for key in ("macro_f1","nll"):
                row["delta_"+key]=row["scores"]["vmi"][key]-row["scores"]["gate_off"][key]
        results.append(row)
    return dict(scope="selection only, uncalibrated, descriptive", bins="left closed, last includes 1",
                difference="normal minus zero gate through the same head", groups=results)


def development_check(parts, scaler, cfg, choices, folder):
    from .runner import dataset, evaluation_frame
    from .training import train_model
    chosen = choices["vmi"]
    trial = replace(cfg, learning_rate=chosen["learning_rate"],dropout=chosen["dropout"])
    name = "vmi_no_reliability"
    train = dataset(*parts["train"],scaler,trial,name)
    valid = dataset(*parts["validation"],scaler,trial,name)
    model = train_model(name,train,valid,trial,17,folder/"mechanism"/name,read_json(folder/"identity.json"))
    ablated = evaluation_frame(model,name,valid,trial)[0]
    ablated.to_csv(folder/"mechanism"/"no_reliability_validation.csv",index=False)
    full = read_table(folder/"vmi_validation_predictions.csv")
    reconcile_predictions(full,parts["validation"][1])
    if not full.session.between("2024-01-01","2024-04-30").all():
        raise ValueError("Gate check requires the 2024 selection partition")
    alternatives = {name:ablated}
    if "concat_two_view" in choices:
        alternatives["concat_two_view"]=read_table(folder/"concat_two_view_validation_predictions.csv")
    write_json(folder/"mechanism.json",paired_diagnostics(full, alternatives))
