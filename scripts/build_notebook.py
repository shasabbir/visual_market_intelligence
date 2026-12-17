"""Build a self-contained notebook from the tested package (no second model implementation)."""
from pathlib import Path
import argparse
import ast
import nbformat as nbf

ROOT=Path(__file__).resolve().parents[1]

def build():
    previous=nbf.read(ROOT/"vmi_kaggle.ipynb",as_version=4) if (ROOT/"vmi_kaggle.ipynb").exists() else None
    sources={f"vmi/{p.name}":p.read_text(encoding="utf-8") for p in sorted((ROOT/"vmi").glob("*.py"))}
    for source in sources.values(): ast.parse(source)
    notebook=nbf.v4.new_notebook()
    cells=[]
    md=lambda text:cells.append(nbf.v4.new_markdown_cell(text))
    code=lambda text:cells.append(nbf.v4.new_code_cell(text))
    md("# Visual Market Intelligence — Kaggle research companion\n\n## Goal\nRun a smoke check first, then a real SIP-data pilot, development comparisons, and frozen final tests. This notebook is self-contained. No research findings are established by its synthetic smoke run. Never execute unknown checkpoints.\n\nKeep the 2025 test unopened until development choices are frozen.")
    md("## Setup\n### 1. Choose a stage and a data route\n`smoke` runs immediately with synthetic fixtures only: it does not download data or train a research experiment. For real data, choose `pilot` plus one route:\n\n- **Upload:** use Kaggle **Add Input** to attach your SIP bars and actual provenance JSON, then set both paths below. Cell 4 lists candidate files but never chooses one or invents metadata.\n- **Alpaca:** choose `DATA_SOURCE = \"alpaca\"`, enable Internet, add the two Kaggle Secrets, and describe your actual permitted SIP access in `ALPACA_LICENSE_NOTE`. Uploaded paths can remain empty for this route. No subscription is purchased and no feed fallback occurs.\n\nEnable a GPU for real training. The locked order is: `pilot` → `development` → historical folds 2022, 2023, and 2024 → `final`. Save each completed notebook version, attach its full `vmi_outputs` directory as the next run's input, and set `RESUME_DIR`. Use `STAGE = \"development\"` with one `HISTORICAL_FOLD` for each fold. Final refuses a missing fold or a changed source/freeze. Changing settings requires rerunning the configuration/preflight cell before execution.")
    code('''STAGE = "smoke"  # smoke, pilot, development, final, export
DATA_SOURCE = "upload"  # upload or alpaca
DATA_PATH = ""  # e.g. /kaggle/input/my-sip-bars/bars.parquet
METADATA_PATH = ""  # e.g. /kaggle/input/my-sip-bars/metadata.json
EVENT_PATH = ""  # optional official FOMC/CPI calendar CSV
RESUME_DIR = ""  # prior VMI output directory attached as Kaggle input
FREEZE_PATH = ""  # final: /kaggle/working/vmi_outputs/development/frozen.json
HISTORICAL_FOLD = None
ALPACA_LICENSE_NOTE = ""  # describe your permission; never put API keys here
INSTALL_MISSING = True
INPUT_READY = False  # editing/re-running configuration invalidates any earlier preflight
EXECUTION_READY = False
print("VMI notebook revision: full-study-readiness-2026-10-27-r5; settings initialized:", STAGE, DATA_SOURCE)
''')
    md("### 2. Check dependencies\nUse the existing Kaggle PyTorch build; this cell never replaces it. Missing dependencies install only when explicitly enabled above. Existing packages are not upgraded just to satisfy unrelated Kaggle tools. Pip diagnostics are preserved; warnings about `bigframes` or `ibis` do not explain missing input files. Actual VMI imports are checked before continuing.")
    code('''import importlib, importlib.util, subprocess, sys
DEPENDENCIES_READY = False
if sys.version_info < (3, 10):
    raise RuntimeError("VMI needs Python 3.10 or newer. Select a compatible Kaggle environment.")
# These setup-only defaults let this cell run after a restart even if cell 1 was skipped.
# They never select a research stage or invent a data source.
if "INSTALL_MISSING" not in globals():
    INSTALL_MISSING = True
    print("INSTALL_MISSING was not initialized; using True for dependency setup only. Run cell 1 before experiments.")
requirements = {"torch": "torch>=2.3,<3", "numpy": "numpy>=1.26,<3", "pandas": "pandas>=2.2,<4",
 "sklearn": "scikit-learn>=1.4,<2", "scipy": "scipy>=1.12,<2", "PIL": "Pillow>=10,<13", "pyarrow": "pyarrow>=15",
 "pandas_market_calendars": "pandas_market_calendars>=4.4,<6", "xgboost": "xgboost>=2,<4",
 "skimage": "scikit-image>=0.23,<1", "requests": "requests>=2.31,<3", "matplotlib": "matplotlib>=3.8,<4"}
missing = [requirement for module, requirement in requirements.items() if importlib.util.find_spec(module) is None]
if missing:
    if not INSTALL_MISSING: raise RuntimeError(f"Install these dependencies first: {missing}")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", "--upgrade-strategy", "only-if-needed", *missing])
for module in requirements:
    try:
        importlib.import_module(module)
    except Exception as exc:
        raise RuntimeError(f"VMI dependency {module} cannot import. Review the pip output; after installing, restart the Kaggle session and rerun from the top. Do not repair unrelated packages automatically.") from exc
print("Dependencies available; research training has not started.")
DEPENDENCIES_READY = True
''')
    md("### 3. Materialize the versioned source package\nThe embedded package is generated from the same source files used by local tests. It writes only inside the notebook's working directory, not into attached inputs. Model code is visible in this cell for inspection.")
    code('''from pathlib import Path
import shutil, sys
BOOTSTRAP_READY = False
INPUT_READY = False
EXECUTION_READY = False
if not globals().get("DEPENDENCIES_READY", False):
    raise RuntimeError("Run cell 2 (Check dependencies) successfully before cell 3. Research training has not started.")
# A missing resume setting means no copy, never automatic recovery from an unknown path.
RESUME_DIR = globals().get("RESUME_DIR", "")
WORK = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path.cwd() / "outputs" / "notebook_validation"
PROJECT = WORK / "vmi_project"
OUTPUT = WORK / "vmi_outputs"
PROJECT.mkdir(parents=True, exist_ok=True)
''' + "SOURCES = " + repr(sources) + '''
for relative, source in SOURCES.items():
    destination = PROJECT / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(source, encoding="utf-8")
sys.path.insert(0, str(PROJECT))
# A rerun must load the new embedded package, not an earlier notebook's cached VMI modules.
import importlib
for module_name in list(sys.modules):
    if module_name == "vmi" or module_name.startswith("vmi."):
        sys.modules.pop(module_name)
importlib.invalidate_caches()
OUTPUT.mkdir(parents=True, exist_ok=True)
if RESUME_DIR:
    resume_source = Path(RESUME_DIR)
    if not resume_source.is_dir():
        raise RuntimeError("RESUME_DIR must point to your saved VMI output directory, not a ZIP or the project source package.")
    resume_identity = (str(resume_source.resolve()), str(OUTPUT.resolve()))
    if globals().get("_COPIED_RESUME_IDENTITY") != resume_identity:
        if any(OUTPUT.iterdir()): raise RuntimeError("Resume destination must be empty; preserve existing runs first")
        shutil.copytree(resume_source, OUTPUT, dirs_exist_ok=True)
        _COPIED_RESUME_IDENTITY = resume_identity
from vmi.config import Config
from vmi.runner import run, run_historical_fold, source_hash
BOOTSTRAP_READY = True
print("Source SHA256:", source_hash())
''')
    md("## Steps\n### 4. Configure and validate inputs\nUploaded bars require `symbol,timestamp,open,high,low,close,volume`; timestamps must include UTC offsets and represent bar starts. Provenance JSON requires provider, SIP feed, `timeframe: 15Min`, raw/split adjustment, extraction date, license, and `timestamp_convention: bar_start_utc`.\n\nFor Alpaca, create Kaggle Secrets named `ALPACA_API_KEY` and `ALPACA_SECRET_KEY` and grant this notebook access. Never print or export secrets. No IEX fallback occurs.\n\nThe complete development matrix is expensive: review the pilot first. Smaller scientific model matrices must be documented; never cap data in development/final stages.")
    code('''INPUT_READY = False
EXECUTION_READY = False
credentials = None
INPUT_SIGNATURE = None
if not globals().get("BOOTSTRAP_READY", False):
    raise RuntimeError("Run cells 1-3 before cell 4: settings, dependencies, then embedded package setup.")
required_settings = ["STAGE", "DATA_SOURCE", "DATA_PATH", "METADATA_PATH", "EVENT_PATH",
                     "FREEZE_PATH", "HISTORICAL_FOLD", "ALPACA_LICENSE_NOTE"]
missing_settings = [name for name in required_settings if name not in globals()]
if missing_settings:
    raise RuntimeError("Run cell 1 (Choose a stage and a data route) first. Missing settings: " + ", ".join(missing_settings))
from vmi.preflight import check_inputs, discover_inputs
from vmi.config import digest

def current_input_signature():
    missing = [name for name in required_settings if name not in globals()]
    if missing:
        raise RuntimeError("Settings were removed or lost after restart. Rerun cell 1 and preflight. Missing: " + ", ".join(missing))
    return digest([STAGE, DATA_SOURCE, DATA_PATH, METADATA_PATH, EVENT_PATH,
                   FREEZE_PATH, HISTORICAL_FOLD, ALPACA_LICENSE_NOTE, source_hash(), cfg.dict()])
cfg = Config(stage=STAGE, data_source=DATA_SOURCE, data_path=DATA_PATH,
    metadata_path=METADATA_PATH, event_path=EVENT_PATH, output_dir=str(OUTPUT), freeze_path=FREEZE_PATH)
if DATA_SOURCE == "upload" and STAGE not in ["smoke", "export"]:
    available = discover_inputs()
    print("Available Kaggle inputs (choose explicitly in cell 1):")
    print("\\n".join(available) if available else "No candidate input files. Use Add Input, or explicitly configure the Alpaca route.")
preflight = check_inputs(cfg, HISTORICAL_FOLD, ALPACA_LICENSE_NOTE)
if STAGE == "final":
    import json
    frozen = json.loads(Path(FREEZE_PATH).read_text(encoding="utf-8"))
    experiment_root = Path(FREEZE_PATH).parent.parent
    required_folds = frozen.get("payload", {}).get("historical_folds_required", [2022, 2023, 2024])
    missing_folds = [year for year in required_folds if not (experiment_root / "historical" / str(year) / "choices.json").is_file()]
    if missing_folds:
        raise RuntimeError(f"Final is locked until these completed fold outputs are restored: {missing_folds}. No 2025 data were requested.")
if DATA_SOURCE == "alpaca" and STAGE not in ["smoke", "export"]:
    try:
        from kaggle_secrets import UserSecretsClient
        secrets = UserSecretsClient()
        credentials = (secrets.get_secret("ALPACA_API_KEY"), secrets.get_secret("ALPACA_SECRET_KEY"))
        if not all(credentials): raise ValueError("Empty credentials")
    except Exception:
        raise RuntimeError("Add and authorize Kaggle Secrets ALPACA_API_KEY and ALPACA_SECRET_KEY, enable Internet, and rerun this cell. Credentials are never printed.") from None
INPUT_SIGNATURE = current_input_signature()
INPUT_READY = True
print("Input preflight:", preflight)
print({"stage": STAGE, "data_source": DATA_SOURCE, "output": str(OUTPUT), "gpu_requested": STAGE not in ["smoke", "export"]})
''')
    md("### 5. Execute the selected stage\n`development` produces a hashed freeze record and reusable checkpoints/scaler. Attach the saved notebook's outputs to the next run before `final`. Changing source or data after freezing is rejected. Synthetic outputs are isolated from research result tables.")
    code('''import json
EXECUTION_READY = False
if not globals().get("INPUT_READY", False):
    raise RuntimeError("Inputs are not ready. Complete cell 4's preflight before executing; no training started.")
if INPUT_SIGNATURE != current_input_signature():
    raise RuntimeError("Settings changed after preflight. Rerun cell 4 before execution; no training started.")
result = (run_historical_fold(cfg, HISTORICAL_FOLD, credentials, ALPACA_LICENSE_NOTE)
          if HISTORICAL_FOLD is not None else run(cfg, credentials, ALPACA_LICENSE_NOTE))
if STAGE == "pilot":
    print(json.dumps({key:value for key,value in result.items() if key != "jobs"}, indent=2, default=str))
    print("Per-model pilot details are saved under", OUTPUT / "pilot")
else:
    print(json.dumps(result, indent=2, default=str))
EXECUTION_READY = True
''')
    md("## Checks\n### 6. Inspect charts or measured summaries\nSmoke images below are synthetic rendering checks, not market evidence. Research summaries are read from executed output files; no values are prefilled.")
    code('''if not globals().get("EXECUTION_READY", False) or not globals().get("INPUT_READY", False) or "result" not in globals():
    raise RuntimeError("Run cells 1-5 successfully before inspecting results. No results were produced by this cell.")
if INPUT_SIGNATURE != current_input_signature():
    raise RuntimeError("Settings changed since execution. Rerun preflight and execution before inspecting results.")
import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display
if STAGE == "smoke":
    from vmi.data import synthetic_bars, validate_bars, prepare_partition, WindowDataset
    from dataclasses import replace
    raw, metadata = synthetic_bars()
    bars, _ = validate_bars(raw, metadata)
    groups, manifest = prepare_partition(bars, ["SPY", "QQQ"], "2023-01-03", "2023-03-31", replace(cfg, max_samples=8))
    sample = WindowDataset(groups, manifest)[0]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for index, axis in enumerate(axes):
        axis.imshow(sample["images"][index].numpy().transpose(1, 2, 0))
        axis.set_title(f"Synthetic fixture — style {index}; identical price history")
        axis.axis("off")
    fig.tight_layout()
    plt.show()
elif STAGE == "pilot" and (OUTPUT / "pilot" / "summary.csv").exists():
    summary = pd.read_csv(OUTPUT / "pilot" / "summary.csv")
    display(summary.head(40))
    progress = pd.DataFrame.from_dict(result["jobs"], orient="index")
    display(progress)
    print("Pilot diagnostics only. These are not locked-test results or evidence of market superiority.")
elif (OUTPUT / "final" / "summary.csv").exists():
    summary = pd.read_csv(OUTPUT / "final" / "summary.csv")
    display(summary.head(40))
    measured = summary[summary["split"] == "test"].groupby("model")["macro_f1"].agg(["mean", "std"])
    measured["mean"].sort_values().plot.barh(xerr=measured["std"].fillna(0), figsize=(9, 7))
    plt.xlabel("Macro-F1 (mean across seeds; error bars = seed SD)")
    plt.title("Executed 2025 in-domain comparison — not an acceptance claim")
    plt.tight_layout()
    plt.show()
''')
    md("## Next Steps\n### 7. Export the evidence bundle\nSave a Kaggle notebook version to preserve outputs. Download `vmi_evidence.zip` and the executed `.ipynb` and return both. For resume/final, preserve the full saved output directory including `.pt` checkpoints and `scaler.pkl`; the compact manuscript bundle deliberately omits large checkpoints and licensed raw data.\n\nAfter smoke, run `pilot`. After its review, run development and historical folds. Finish manuscript claims only after checking actual predictions, splits, baselines, failures, and costs. A failed coverage requirement or negative result must be reported, not removed.")
    code('''if not globals().get("BOOTSTRAP_READY", False):
    raise RuntimeError("Run cells 1-3 before exporting. To export saved runs only, explicitly use STAGE='export'.")
from pathlib import Path
from vmi.runner import export_evidence
archive = export_evidence(OUTPUT)
print("Return this evidence archive and the executed notebook:", archive)
if Path("/kaggle/working").exists():
    from IPython.display import FileLink, display
    display(FileLink(archive))
''')
    notebook.cells=cells
    if previous is not None and len(previous.cells)==len(cells):
        for cell,old in zip(cells,previous.cells):
            if old.cell_type==cell.cell_type and old.get("id"): cell["id"]=old["id"]
    # Keep the embedded package inspectable, but avoid a huge expanded bootstrap cell.
    notebook.cells[6].metadata.update({"jupyter":{"source_hidden":True},"collapsed":True})
    notebook.metadata={"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},
        "language_info":{"name":"python","version":"3.10"},"vmi":{"revision":"full-study-readiness-2026-10-27-r5","synthetic_default":True,"source_files":list(sources)}}
    nbf.validate(notebook); nbf.write(notebook,ROOT/"vmi_kaggle.ipynb")
    print("Built portable notebook:",len(cells),"cells")

if __name__=="__main__": build()
