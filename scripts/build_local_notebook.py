"""Generate the Windows/Jupyter study entry point from versioned notebook cells."""
from pathlib import Path

import nbformat as nbf


ROOT = Path(__file__).resolve().parents[1]
REVISION = "local-windows-r1"


def build():
    nb = nbf.v4.new_notebook()
    nb.cells = [
        nbf.v4.new_markdown_cell(f"""# Visual Market Intelligence | Local GPU study

Revision `{REVISION}`. Open this notebook in the copied project folder using the **VMI GPU (Python 3.12)** kernel. See `plan.md` for Windows setup. The notebook imports the adjacent `vmi/` package and saves checkpoints and evidence to local disk.

Run in order: **smoke → pilot → development → folds 2022, 2023, 2024 → final**. Start a new kernel after changing project code. Change settings in cell 1 and run all cells from the top for each stage. Keep the project folder on an SSD if available.

`smoke` uses synthetic inputs. If CUDA is available, it also tests a mixed precision forward/backward update using the configured microbatch size. Real stages require CUDA in the selected kernel. Start with a microbatch of 32 and effective batch of 128. If the pilot runs out of GPU memory, try 16 before development and use a new run directory."""),
        nbf.v4.new_code_cell('''STAGE = "smoke"  # smoke, pilot, development, final, export
HISTORICAL_FOLD = None  # for a fold, use development and set 2022, 2023, or 2024
PROJECT_ROOT = "."  # folder containing vmi/, plan.md and this notebook
RUN_DIR = "outputs/workstation_study"  # same directory from development through final
MICRO_BATCH = 32  # must divide the fixed effective batch of 128

DATA_SOURCE = "alpaca"  # alpaca or upload
ALPACA_ENV_FILE = ".env"  # private, ignored, contains ALPACA_API_KEY and ALPACA_SECRET_KEY
ALPACA_LICENSE_NOTE = ""  # describe actual authorized SIP use and restrictions
DATA_PATH = ""  # for upload: local CSV/Parquet file or bars-only directory
METADATA_PATH = ""  # for upload: provider/provenance JSON
EVENT_PATH = ""  # optional official FOMC/CPI calendar CSV
INPUT_READY = False
EXECUTION_READY = False
'''),
        nbf.v4.new_markdown_cell("""## Prepare the run

With `alpaca`, recreate `.env` securely on this PC and set the license note above. Internet access is needed for downloads. With `upload`, select local SIP bars and provenance. Keep the 2025 files separate from development. For smoke, credentials and input files are unnecessary.

Smoke and pilot outputs are saved in separate sibling directories so they stay outside full-study exports. On a restart, rerun the same stage with the same `RUN_DIR`, microbatch, source, and data. Use one kernel per run directory."""),
        nbf.v4.new_code_cell('''INPUT_READY = False
EXECUTION_READY = False

from pathlib import Path
import json
import shutil
import sys

setting_names = (
    "STAGE", "HISTORICAL_FOLD", "PROJECT_ROOT", "RUN_DIR", "MICRO_BATCH",
    "DATA_SOURCE", "ALPACA_ENV_FILE", "ALPACA_LICENSE_NOTE", "DATA_PATH",
    "METADATA_PATH", "EVENT_PATH",
)

def settings_signature():
    try:
        return tuple(globals()[name] for name in setting_names)
    except KeyError as exc:
        raise RuntimeError("Run the settings cell before preparing the notebook.") from exc

signature = settings_signature()
if not isinstance(MICRO_BATCH, int) or MICRO_BATCH <= 0 or 128 % MICRO_BATCH:
    raise ValueError("MICRO_BATCH must be a positive divisor of 128.")
root = Path(PROJECT_ROOT).expanduser().resolve()
if not (root / "vmi" / "runner.py").is_file() or not (root / "plan.md").is_file():
    raise FileNotFoundError("Set PROJECT_ROOT to the copied project folder containing vmi/ and plan.md.")
sys.path.insert(0, str(root))

try:
    import torch
    from vmi.config import Config, digest
    from vmi.preflight import check_inputs
    from vmi.runner import run, run_historical_fold, source_hash
except ImportError as exc:
    raise RuntimeError("Select the configured VMI kernel and install the project dependencies. See plan.md.") from exc

if Path(sys.modules["vmi.runner"].__file__).resolve().parent != root / "vmi":
    raise RuntimeError("The kernel imported a different VMI project earlier. Restart the kernel and rerun the notebook.")
code_hash = source_hash()
if globals().get("imported_source_hash", code_hash) != code_hash:
    raise RuntimeError("VMI source files changed. Restart the kernel before running the new version.")
imported_source_hash = code_hash

def local_path(value):
    return str((root / Path(value).expanduser()).resolve()) if value else ""

if not str(RUN_DIR).strip():
    raise ValueError("Set RUN_DIR to a dedicated folder for this experiment.")
study_path = Path(local_path(RUN_DIR))
output = study_path
if STAGE in ("smoke", "pilot"):
    output = study_path.with_name(f"{study_path.name}_{STAGE}")
freeze_path = study_path / "development" / "frozen.json"
if STAGE == "export" and (not output.is_dir() or not any(output.iterdir())):
    raise FileNotFoundError("Set RUN_DIR to an existing study output folder before exporting.")
cfg = Config(
    stage=STAGE, output_dir=str(output), freeze_path=str(freeze_path),
    data_source=DATA_SOURCE, data_path=local_path(DATA_PATH),
    metadata_path=local_path(METADATA_PATH), event_path=local_path(EVENT_PATH),
    batch_size=MICRO_BATCH, num_workers=0,
)
real_stage = STAGE in ("pilot", "development", "final")
has_cuda = STAGE != "export" and torch.cuda.is_available()
if real_stage and not has_cuda:
    raise RuntimeError(
        "CUDA is unavailable in this Jupyter kernel. Verify the NVIDIA driver and CUDA-enabled PyTorch in the VMI environment, then restart the kernel. The real stage did not start."
    )
if has_cuda:
    try:
        torch.ones((16, 16), device="cuda").square().sum().item()
    except RuntimeError as exc:
        raise RuntimeError("The CUDA build loaded but a GPU operation failed. Check the driver and the selected PyTorch build.") from exc
    gpu_info = torch.cuda.get_device_properties(0)
    print(f"GPU: {gpu_info.name} | {gpu_info.total_memory / 2**30:.1f} GiB VRAM")
elif STAGE == "smoke":
    print("CPU smoke environment. Real training requires CUDA.")

preflight = check_inputs(cfg, HISTORICAL_FOLD, ALPACA_LICENSE_NOTE, input_root=root / "data")
if STAGE == "final":
    frozen = json.loads(freeze_path.read_text(encoding="utf-8"))
    payload = frozen["payload"]
    if digest(payload) != frozen["sha256"] or payload["source_hash"] != code_hash:
        raise ValueError("Restore the matching original freeze and source or rerun development before final.")
    if payload["config"]["batch_size"] != MICRO_BATCH:
        raise ValueError("Set MICRO_BATCH to the value used to freeze development.")
    if payload["config"]["data_source"] != DATA_SOURCE:
        raise ValueError("Use the same data source route as the frozen development run.")
    for year in payload.get("historical_folds_required", [2022, 2023, 2024]):
        fold = study_path / "historical" / str(year)
        if not (fold / "identity.json").is_file():
            raise FileNotFoundError(f"Missing historical fold {year}. Run that fold before opening 2025.")
        identity = json.loads((fold / "identity.json").read_text(encoding="utf-8"))
        origin = identity["origin"]
        if origin["source_hash"] != code_hash or origin["data_hash"] != payload["identity"]["data_hash"]:
            raise ValueError(f"Historical fold {year} belongs to different code or data.")
        required = [fold / "choices.json", fold / "test_manifest.csv"]
        for name in payload["config"]["models"]:
            required.extend(fold / name / "test" / file for file in ("predictions.csv", "metrics.json"))
        if any(not path.is_file() or path.stat().st_size == 0 for path in required):
            raise FileNotFoundError(f"Historical fold {year} is incomplete. Finish the held-out evaluation before opening 2025.")

if real_stage and DATA_SOURCE == "alpaca":
    from scripts.run_local_pilot import read_alpaca_env
    env_path = Path(local_path(ALPACA_ENV_FILE)) if ALPACA_ENV_FILE else None
    if env_path is None or not env_path.is_file():
        raise FileNotFoundError("Create the private .env file described in plan.md and set ALPACA_ENV_FILE.")
    read_alpaca_env(env_path)  # verify locally; do not retain or display the values here

output.mkdir(parents=True, exist_ok=True)
free_gib = shutil.disk_usage(output).free / 2**30
print(f"Python: {sys.executable} | torch {torch.__version__} | CUDA build: {torch.version.cuda}")
print(f"Source SHA-256: {code_hash}")
print(f"Output: {output} | free space: {free_gib:.1f} GiB")
print(preflight)
INPUT_READY = True
'''),
        nbf.v4.new_markdown_cell("""## Execute and check the selected stage

After the pilot inspect `pilot/pilot.json`, coverage, `history.json` and `runtime.json`. Confirm all 26 jobs completed and measure time, peak GPU memory and AMP overflow behavior before beginning the full matrix. Final uses the frozen development choices and requires the held-out fold artifacts in `RUN_DIR`. The first final run will add the locked 2025 data."""),
        nbf.v4.new_code_cell('''EXECUTION_READY = False
if not globals().get("INPUT_READY"):
    raise RuntimeError("Complete the preflight cell before execution.")
if settings_signature() != signature or source_hash() != code_hash:
    raise RuntimeError("Settings or code changed since preflight. Rerun from the top before execution.")

def execute_stage():
    credentials = read_alpaca_env(env_path) if real_stage and DATA_SOURCE == "alpaca" else None
    if HISTORICAL_FOLD is not None:
        return run_historical_fold(cfg, HISTORICAL_FOLD, credentials, ALPACA_LICENSE_NOTE)
    return run(cfg, credentials, ALPACA_LICENSE_NOTE)

result = execute_stage()
print(json.dumps({key: value for key, value in result.items() if key != "jobs"}, indent=2, default=str))
if result.get("status") == "failed":
    raise RuntimeError(f"Pilot failed. Inspect {output / 'pilot' / 'pilot.json'} and the per-model failure files.")
EXECUTION_READY = True
'''),
        nbf.v4.new_code_cell('''if not globals().get("EXECUTION_READY") or settings_signature() != signature:
    raise RuntimeError("Execute the currently selected stage before inspecting evidence.")

if STAGE == "smoke":
    from dataclasses import replace
    import matplotlib.pyplot as plt
    from vmi.data import FEATURES, synthetic_bars, validate_bars, prepare_partition, WindowDataset
    from vmi.models import VMI, objective
    from vmi.artifacts import write_json

    raw, metadata = synthetic_bars()
    bars, _ = validate_bars(raw, metadata)
    groups, manifest = prepare_partition(bars, ["SPY", "QQQ"], "2023-01-03", "2023-03-31", replace(cfg, max_samples=8))
    sample = WindowDataset(groups, manifest)[0]

    def cuda_smoke():
        torch.cuda.reset_peak_memory_stats()
        model = VMI(len(FEATURES)).cuda()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        scaler = torch.amp.GradScaler("cuda", init_scale=1024)
        batch = {key: value.unsqueeze(0).expand((MICRO_BATCH, *value.shape)).contiguous().cuda()
                 for key, value in sample.items()}
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            loss, _ = objective(model(batch), batch)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        if not torch.isfinite(loss).item() or not gradients or not all(torch.isfinite(g).all().item() for g in gradients):
            raise FloatingPointError("The synthetic CUDA/AMP check produced nonfinite loss or gradients.")
        scaler.step(optimizer)
        scaler.update()
        torch.cuda.synchronize()
        return {"status": "passed", "synthetic": True, "gpu": gpu_info.name, "microbatch": MICRO_BATCH,
                "torch": str(torch.__version__), "cuda": torch.version.cuda,
                "peak_gpu_bytes": torch.cuda.max_memory_allocated(), "source_hash": code_hash}

    gpu_check = cuda_smoke() if has_cuda else {"status": "skipped", "reason": "CUDA unavailable", "synthetic": True}
    write_json(output / "smoke" / "cuda_check.json", gpu_check)
    print(gpu_check)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for index, axis in enumerate(axes):
        axis.imshow(sample["images"][index].numpy().transpose(1, 2, 0))
        axis.set_title(f"Synthetic fixture | chart style {index}")
        axis.axis("off")
    fig.tight_layout()
    plt.show()
elif STAGE in ("pilot", "final"):
    import pandas as pd
    from IPython.display import display
    display(pd.read_csv(output / STAGE / "summary.csv").head(30))
'''),
        nbf.v4.new_markdown_cell("""## Save and export

Save the executed notebook and preserve the full study directory for continuation. The compact evidence ZIP is for review. It omits the raw data cache, large PyTorch checkpoints and the fitted scaler. If you copy the study to another PC, preserve the full outputs and arrange separate authorized access to the exact data."""),
        nbf.v4.new_code_cell('''if not globals().get("EXECUTION_READY") or settings_signature() != signature:
    raise RuntimeError("Execute the currently selected stage before exporting evidence.")
from vmi.runner import export_evidence
archive = result.get("archive") or export_evidence(output)
print("Evidence ZIP:", archive)
'''),
    ]
    nb.metadata = {
        "kernelspec": {"display_name": "VMI GPU (Python 3.12)", "language": "python", "name": "vmi-gpu"},
        "language_info": {"name": "python", "version": "3.12"},
        "vmi": {"revision": REVISION, "synthetic_default": True},
    }
    path = ROOT / "vmi_local.ipynb"
    if path.is_file():
        previous = nbf.read(path, as_version=4)
        if len(previous.cells) == len(nb.cells):
            for new, old in zip(nb.cells, previous.cells):
                if new.cell_type == old.cell_type:
                    new.id = old.id
    nbf.validate(nb)
    nbf.write(nb, path)
    print(f"Built {path.name}: {len(nb.cells)} cells")


if __name__ == "__main__":
    build()
