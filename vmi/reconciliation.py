"""Independent prediction/manifest and probability checks."""
import numpy as np


def reconcile_predictions(predictions,manifest):
    keys=["symbol","timestamp"]; columns=["p_down","p_flat","p_up"]
    for name,frame in [("predictions",predictions),("manifest",manifest)]:
        if not set(keys+["y"]).issubset(frame.columns): raise ValueError(f"Missing reconciliation keys/labels in {name}")
        if frame.duplicated(keys).any(): raise ValueError(f"Duplicate sample keys in {name}")
    a=predictions.set_index(keys).sort_index(); b=manifest.set_index(keys).sort_index()
    if not a.index.equals(b.index): raise ValueError("Predictions do not match the independent split manifest")
    if not np.array_equal(a.y.to_numpy(),b.y.to_numpy()): raise ValueError("Prediction labels do not match manifest")
    for column in ["entry","exit","log_return","bar_index","volatility"]:
        if column in b:
            if column not in a or not np.allclose(a[column],b[column],rtol=1e-10,atol=1e-12):
                raise ValueError(f"Prediction {column} differs from manifest")
    for column in ["session","available_at","feature_start","label_end"]:
        if column in b and (column not in a or not np.array_equal(a[column].astype(str),b[column].astype(str))):
            raise ValueError(f"Prediction {column} differs from manifest")
    if not set(columns).issubset(a.columns): raise ValueError("Missing predicted class probabilities")
    probabilities=a[columns].to_numpy(float)
    if not np.isfinite(probabilities).all() or (probabilities<0).any() or (probabilities>1).any():
        raise ValueError("Invalid predicted probabilities")
    if not np.allclose(probabilities.sum(1),1,rtol=0,atol=1e-6): raise ValueError("Class probabilities do not sum to one")
    return dict(status="reconciled",samples=len(a),labels_match=True,keys_match=True,probabilities_valid=True)
