"""Audit the development freeze and every held-out fold before any final acquisition."""
from pathlib import Path
import json
import numpy as np

from .artifacts import write_json, frame_digest
from .config import Config, digest
from .data import file_hash, read_table
from .evaluation import metrics, trading, risk_coverage
from .reconciliation import reconcile_predictions

PROBS = ["p_down", "p_flat", "p_up"]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def compare(expected, saved, label):
    if isinstance(expected, dict):
        for key, value in expected.items():
            require(key in saved, f"{label} lacks {key}")
            compare(value, saved[key], label + "/" + key)
    elif isinstance(expected, list):
        require(len(expected) == len(saved), f"Length mismatch in {label}")
        for i, (a, b) in enumerate(zip(expected, saved)):
            compare(a, b, f"{label}/{i}")
    elif isinstance(expected, (float, int, np.number)):
        require(np.isclose(expected, saved, atol=1e-8, rtol=1e-7), f"Mismatch in {label}")
    else:
        require(expected == saved, f"Mismatch in {label}")


def check_predictions(folder, manifest, seed, decision, cfg, symbols):
    predictions = read_table(folder/"predictions.csv")
    reconcile_predictions(predictions, manifest)
    require(predictions.seed.eq(seed).all(), f"Seed mismatch in {folder}")
    saved = read_json(folder/"metrics.json")
    values = metrics(predictions.y, predictions[PROBS].to_numpy())
    compare(values, saved, str(folder))
    compare(risk_coverage(predictions), saved["risk_coverage"], "risk coverage")
    for field in ("high_volatility","event_session","fomc_session","cpi_session"):
        if field in predictions:
            for value,subset in predictions.groupby(field):
                compare(metrics(subset.y,subset[PROBS].to_numpy()),saved["strata"][f"{field}={value}"],field)
    threshold = decision["threshold"]
    expected = {}
    if threshold is not None:
        for cost in cfg.costs_bps:
            expected[str(cost)] = trading(predictions, threshold, cost, universe=symbols)[0]
    require(set(saved["economics"]) == set(expected), f"Cost mismatch in {folder}")
    compare(expected, saved["economics"], "economics")
    return dict(samples=len(predictions), macro_f1=values["macro_f1"],
                predictions_sha256=file_hash(folder/"predictions.csv"), metrics_sha256=file_hash(folder/"metrics.json"))


def verify_selection(folder, identity, config):
    from .runner import NUMERIC, CONVENTIONAL
    selected = read_json(folder/"choices.json")
    choices = selected["choices"]
    require(set(choices) == set(config.models), f"Selection incomplete in {folder}")
    winners = [max((name for name in family if name in choices), key=lambda name: choices[name]["score"])
               for family in (NUMERIC, CONVENTIONAL)]
    require(selected["comparators"] == winners, "Comparator mismatch")
    for name, decision in choices.items():
        require(np.isfinite(decision["score"]) and 0 <= decision["score"] <= 1, f"Invalid score for {name}")
        require(np.exp(-3) <= decision["temperature"] <= np.exp(3), f"Bad temperature for {name}")
        require(decision["threshold"] in [None,.5,.55,.6,.65,.7,.75], f"Bad threshold for {name}")
        if name != "ensemble":
            path = folder/decision["path"]
            spec = read_json(path/"spec.json")
            require(spec["identity"] == identity and spec["seed"] == 17, f"Wrong selected spec for {name}")
            if name != "xgboost":
                require(spec["model"]==name and all(spec[k]==decision[k] for k in ("dropout","learning_rate")),
                        f"Model settings mismatch for {name}")
            weights = path/("model.json" if name == "xgboost" else "best.pt")
            require(weights.is_file() and weights.stat().st_size > 0, f"Missing weights for {name}")
    return selected


def verify_before_final(root, source):
    root = Path(root)
    dev = root/"development"
    frozen = read_json(dev/"frozen.json")
    payload = frozen["payload"]
    require(digest(payload) == frozen["sha256"] and source == payload["source_hash"], "Wrong freeze or source")
    config = Config(**payload["config"])
    required = [2022, 2023, 2024]
    require(payload["historical_folds_required"] == required and payload["final_test_year"] == 2025,
            "Wrong historical years")
    require(config.stage == "development" and not config.max_samples and payload["identity"]["synthetic"] is False,
            "Invalid development configuration")
    require(config.scientific_dict()==Config().scientific_dict() | {"batch_size":config.batch_size},
            "Study matrix or scientific settings differ from the workstation protocol")
    dev_identity = read_json(dev/"identity.json")
    require(dev_identity["origin"] == payload["identity"] and dev_identity["origin"]["source_hash"] == source,
            "Development identity mismatch")
    require(dev_identity["scientific_config"] == config.scientific_dict(), "Development configuration mismatch")
    require(file_hash(dev/"scaler.pkl") == payload["scaler_sha256"], "Training scaler changed")
    required_files={"mechanism.json","choices.json","identity.json"}
    for name,decision in payload["choices"].items():
        if name!="ensemble":
            required_files.update(f"{decision['path']}/{suffix}" for suffix in
                                  ("spec.json","model.json" if name=="xgboost" else "best.pt"))
    require(set(payload["selected_hashes"])==required_files,"Incomplete freeze")
    for key, sha in payload["selected_hashes"].items():
        require(file_hash(dev/key) == sha, f"Selected artifact changed: {key}")
    selection = verify_selection(dev, dev_identity, config)
    require(selection == {k:payload[k] for k in ("choices","comparators")}, "Development choices changed")
    audit = dict(freeze=frozen["sha256"], source_hash=source, data_hash=payload["identity"]["data_hash"], folds={})
    for year in required:
        fold = root/"historical"/str(year)
        identity = read_json(fold/"identity.json")
        origin = identity["origin"]
        require(origin["source_hash"] == source and origin["data_hash"] == audit["data_hash"]
                and origin["test_year"] == year and identity["scientific_config"] == config.scientific_dict(),
                f"Fold identity mismatch for {year}")
        selected = verify_selection(fold, identity, config)
        manifest = read_table(fold/"test_manifest.csv")
        require(len(manifest)>0 and manifest.session.str.startswith(str(year)+"-").all()
                and set(manifest.symbol) == set(config.symbols), f"Invalid test coverage for {year}")
        require(frame_digest(manifest) == identity["splits"]["test"], f"Test manifest changed for {year}")
        require(manifest.feature_start.str.startswith(str(year)+"-").all()
                and manifest.label_end.str.startswith(str(year)+"-").all(), "Fold crosses year boundary")
        returns=np.log(manifest.exit/manifest.entry)
        require(np.allclose(returns,manifest.log_return,rtol=1e-10,atol=1e-12)
                and np.array_equal(manifest.y,np.where(returns>config.label_threshold,2,
                                     np.where(returns < -config.label_threshold,0,1))),"Incorrect held-out labels")
        reports = {}
        for name, decision in selected["choices"].items():
            reports[name] = check_predictions(fold/name/"test", manifest, 17, decision, config, config.symbols)
        audit["folds"][str(year)] = reports
    write_json(root/"before_final_verification.json", audit)
    return audit
