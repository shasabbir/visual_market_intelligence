"""Build a self-contained notebook from the tested package (no second model implementation)."""
from pathlib import Path
import argparse
import ast
import nbformat as nbf

ROOT=Path(__file__).resolve().parents[1]

def build():
    sources={f"vmi/{p.name}":p.read_text(encoding="utf-8") for p in sorted((ROOT/"vmi").glob("*.py"))}
    for source in sources.values(): ast.parse(source)
    notebook=nbf.v4.new_notebook()
    cells=[]
    md=lambda text:cells.append(nbf.v4.new_markdown_cell(text))
    code=lambda text:cells.append(nbf.v4.new_code_cell(text))
    md("# Visual Market Intelligence — Kaggle research companion\n\n## Goal\nRun a smoke check first, then a real SIP-data pilot, development comparisons, and frozen final tests. This notebook is self-contained. No research findings are established by its synthetic smoke run. Never execute unknown checkpoints.\n\nKeep the 2025 test unopened until development choices are frozen.")
    md("## Setup\n### 1. Choose a stage\nKaggle: enable a GPU for real training; Internet is needed for dependency installation or Alpaca downloads. Uploaded data can run offline once dependencies are available. `smoke` uses only synthetic fixtures and is the default. Use `HISTORICAL_FOLD=2022`, `2023`, or `2024` for historical fold runs; leave it `None` otherwise.")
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
''')
    md("### 2. Check dependencies\nUse the existing Kaggle PyTorch build; this cell never replaces it. Missing dependencies install only when explicitly enabled above. Actual package versions are captured with each run.")
    code('''import importlib.util, subprocess, sys
requirements = {"torch": "torch>=2.3,<3", "numpy": "numpy>=1.26,<3", "pandas": "pandas>=2.2,<4",
 "sklearn": "scikit-learn>=1.4,<2", "scipy": "scipy>=1.12,<2", "PIL": "Pillow>=10,<13", "pyarrow": "pyarrow>=15",
 "pandas_market_calendars": "pandas_market_calendars>=4.4,<6", "xgboost": "xgboost>=2,<4",
 "skimage": "scikit-image>=0.23,<1", "requests": "requests>=2.31,<3", "matplotlib": "matplotlib>=3.8,<4"}
missing = [requirement for module, requirement in requirements.items() if importlib.util.find_spec(module) is None]
if missing:
    if not INSTALL_MISSING: raise RuntimeError(f"Install these dependencies first: {missing}")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", *missing])
print("Dependencies available; research training has not started.")
''')
    md("### 3. Materialize the versioned source package\nThe embedded package is generated from the same source files used by local tests. It writes only inside the notebook's working directory, not into attached inputs. Model code is visible in this cell for inspection.")
    code('''from pathlib import Path
import shutil, sys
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
OUTPUT.mkdir(parents=True, exist_ok=True)
if RESUME_DIR:
    if any(OUTPUT.iterdir()): raise RuntimeError("Resume destination must be empty; preserve existing runs first")
    shutil.copytree(RESUME_DIR, OUTPUT, dirs_exist_ok=True)
from vmi.config import Config
from vmi.runner import run, run_historical_fold, source_hash
print("Source SHA256:", source_hash())
''')
    md("## Steps\n### 4. Configure and validate inputs\nUploaded bars require `symbol,timestamp,open,high,low,close,volume`; timestamps must include UTC offsets and represent bar starts. Provenance JSON requires provider, SIP feed, `timeframe: 15Min`, raw/split adjustment, extraction date, license, and `timestamp_convention: bar_start_utc`.\n\nFor Alpaca, create Kaggle Secrets named `ALPACA_API_KEY` and `ALPACA_SECRET_KEY` and grant this notebook access. Never print or export secrets. No IEX fallback occurs.\n\nThe complete development matrix is expensive: review the pilot first. Smaller scientific model matrices must be documented; never cap data in development/final stages.")
    code('''cfg = Config(stage=STAGE, data_source=DATA_SOURCE, data_path=DATA_PATH,
    metadata_path=METADATA_PATH, event_path=EVENT_PATH, output_dir=str(OUTPUT), freeze_path=FREEZE_PATH)
credentials = None
if DATA_SOURCE == "alpaca" and STAGE not in ["smoke", "export"]:
    from kaggle_secrets import UserSecretsClient
    secrets = UserSecretsClient()
    credentials = (secrets.get_secret("ALPACA_API_KEY"), secrets.get_secret("ALPACA_SECRET_KEY"))
print({"stage": STAGE, "data_source": DATA_SOURCE, "output": str(OUTPUT), "gpu_requested": STAGE not in ["smoke", "export"]})
''')
    md("### 5. Execute the selected stage\n`development` produces a hashed freeze record and reusable checkpoints/scaler. Attach the saved notebook's outputs to the next run before `final`. Changing source or data after freezing is rejected. Synthetic outputs are isolated from research result tables.")
    code('''import json
result = (run_historical_fold(cfg, HISTORICAL_FOLD, credentials, ALPACA_LICENSE_NOTE)
          if HISTORICAL_FOLD is not None else run(cfg, credentials, ALPACA_LICENSE_NOTE))
print(json.dumps(result, indent=2, default=str))
''')
    md("## Checks\n### 6. Inspect charts or measured summaries\nSmoke images below are synthetic rendering checks, not market evidence. Research summaries are read from executed output files; no values are prefilled.")
    code('''import matplotlib.pyplot as plt
import pandas as pd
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
    code('''from vmi.runner import export_evidence
archive = export_evidence(OUTPUT)
print("Return this evidence archive and the executed notebook:", archive)
if Path("/kaggle/working").exists():
    from IPython.display import FileLink, display
    display(FileLink(archive))
''')
    notebook.cells=cells
    # Keep the embedded package inspectable, but avoid a huge expanded bootstrap cell.
    notebook.cells[6].metadata.update({"jupyter":{"source_hidden":True},"collapsed":True})
    notebook.metadata={"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},
        "language_info":{"name":"python","version":"3.10"},"vmi":{"synthetic_default":True,"source_files":list(sources)}}
    nbf.validate(notebook); nbf.write(notebook,ROOT/"vmi_kaggle.ipynb")
    print("Built portable notebook:",len(cells),"cells")

if __name__=="__main__": build()
