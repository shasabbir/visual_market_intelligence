# VMI project handoff and study plan

**Completed on 1 January 2027 local time.** The authorized final run, all three historical folds, metric reconciliation and manuscript build are complete. See section 21 and [the evidence guide](results/market_study/README.md). Earlier entries record the state at the time. The 2025 test set has been evaluated and must not serve as a fresh holdout for further model development.

## 1. Start here on the new PC

The project is **Visual Market Intelligence: Price-Grounded Fusion for Intraday Market Prediction**. All research stages will run in **`vmi_local.ipynb` on the new Windows PC** with the user-reported RTX 4090 (24 GB VRAM), 14th-generation Core i9 and 64 GB RAM. The earlier CPU pilot is recorded in the handoff only. On this PC the new real-data pilot and replay passed. Follow §14 for the uncapped study.

| Item | Status at this handoff | Where to check |
| --- | --- | --- |
| Working source | `vmi-0.2`; working tree contains changes and untracked code beyond the Git commit | `vmi/`, `scripts/`, `tests/`, `configs/`; preserve the live files byte for byte |
| Local notebook | `vmi_local.ipynb`, revision `local-windows-r1`. Uses the adjacent versioned package, CUDA preflight, local data or `.env`, and persistent output directories | `scripts/build_local_notebook.py`, §9 |
| Local validation | 83 tests passed. The current RTX 4090 passed smoke, synthetic pilot and recovery checks | [Workstation report](results/workstation_20261229/README.md) |
| Previous market pilot (originals absent here) | CPU, SPY/QQQ 2018–2024, 26/26 jobs, 91,211 of 91,212 expected regular-session bars | `outputs/local_market_pilot_20261027_r1/pilot/pilot.json`; read `research/pilot_report_20261027.md` |
| GPU pilot and full study | GPU pilot passed, development started. See §14 for the remaining milestones | `outputs/workstation_study_pilot/` and `outputs/workstation_study/` after execution |
| IEEE Access draft | Methods and implementation checks. Nine-page official-class PDF, 40 references and three editable figures | `paper/main.tex`, `paper/README.md`, `research/reference-audit/audit.md` |

An incoming collaborator can use this prompt after copying the project:

> Read `plan.md`, then inspect the referenced code and local evidence. Resume at the first outstanding milestone in `vmi_local.ipynb`. Keep both 2025 sets locked until explicitly requested and the development and historical checks pass. Keep synthetic, pilot, and full-study evidence distinct. Update this handoff with actual run paths, checks, failures, and the next action. Revise the IEEE Access draft in steps once results have been reconciled.

Use [Transfer the working project](#2-transfer-the-working-project) to move the files, [Run and resume locally](#9-run-and-resume-locally) for experiments, and [Evidence review and manuscript milestones](#10-evidence-review-and-manuscript-milestones) to integrate outputs. Sections 3–8 record the scientific decisions.

## 2. Transfer the working project

Use a new folder on a private drive or on the destination PC. A Git clone misses the current local edits and untracked files, as well as ignored research assets. `vmi_code_20261027.zip` is a code-only export. `vmi_project.zip` is an older curated package. Use the current working files as the source of truth.

| Copy | Contents and reason |
| --- | --- |
| Root files | `plan.md`, `README.md`, `requirements.txt`, `pytest.ini`, `.gitignore`, `vmi_local.ipynb`, `vmi_kaggle.ipynb` (legacy notebook and its regression fixture), and the supplied IEEE Access base paper PDF |
| `vmi/`, `scripts/`, `tests/`, `configs/` | Current package, notebook and figure generators, preflight/recovery/analysis tools, tests and example settings |
| `paper/` | Entire editable IEEE Access project: entry point, sections, bibliography, class/style/fonts, figure SVGs and exports, generated table placeholder, template provenance, and old PDFs for historical reference |
| `research/`, `Good_paper_instructions/` | Literature rationale, reference and claim ledgers, notices audit, PDF index, validation and pilot reports, supplied writing guidance and example |
| `outputs/` | Prior smoke runs and all local pilot history, including the failed `r5` run, successful `r6` and market runs, configs, split manifests, logs, predictions, and checkpoints. The current tree is about 0.8 GiB, excluding the licensed raw cache |
| Any newer runs | Preserve each full run tree, exact executed notebook, environment, and compact evidence ZIP. Store separate runs in distinct directories |

Keep `.env`, `.env.*`, `kaggle.json`, and other credential files out of the project copy. Recreate secrets separately on the destination as needed. Rebuild `.venv`, Python caches, and scratch extractions. `.git` is optional if you want history and the original change tracking; preserve it privately after checking the history/configuration. Old ZIPs are optional historical snapshots. Project-level `tmp/` contains regenerable scratch output.

The pilot cache is `outputs/local_market_pilot_20261027_r1/data_cache/` and contains licensed SPY/QQQ bars. The default copy below excludes directories named `data_cache`. Move the cache or any private uploaded dataset separately only where the provider terms permit it, or re-download through authorized SIP access. Check the sharing terms for derived predictions too: manifests and per-sample predictions can contain bar prices. Keep evidence and full output trees private unless their contents are cleared for sharing.

### Windows copy command

Run in PowerShell **from the original project root**, after saving your files and allowing any active writes to finish. Set the destination to a new folder outside the source, for example on your transfer drive. The destination path itself must not already exist. Copy this resulting folder to the other PC, preserving its structure.

```powershell
$vmiSource = (Get-Location).Path
$vmiDestination = [IO.Path]::GetFullPath('E:\VMI-Thesis')  # replace with your own destination
$vmiSourcePrefix = $vmiSource.TrimEnd([IO.Path]::DirectorySeparatorChar) + [IO.Path]::DirectorySeparatorChar
if ($vmiDestination.StartsWith($vmiSourcePrefix, [StringComparison]::OrdinalIgnoreCase)) {
    throw 'Place the destination outside the source tree.'
}
$vmiRoots = @(
    'plan.md', 'README.md', 'requirements.txt', 'pytest.ini', '.gitignore',
    'vmi_local.ipynb', 'vmi_kaggle.ipynb',
    'A_Multi-Modal_Approach_Using_a_Hybrid_Vision_Transformer_and_Temporal_Fusion_Transformer_Model_for_Stock_Price_Movement_Classification.pdf'
)
$vmiFolders = @('vmi', 'scripts', 'tests', 'configs', 'paper', 'research', 'Good_paper_instructions', 'outputs')
foreach ($vmiItem in ($vmiRoots + $vmiFolders)) {
    if (-not (Test-Path -LiteralPath (Join-Path $vmiSource $vmiItem))) { throw "Missing project item: $vmiItem" }
}
if (Test-Path -LiteralPath $vmiDestination) { throw 'Choose a new destination folder.' }
New-Item -ItemType Directory -Path $vmiDestination -ErrorAction Stop | Out-Null
foreach ($vmiItem in $vmiRoots) {
    Copy-Item -LiteralPath (Join-Path $vmiSource $vmiItem) -Destination $vmiDestination -ErrorAction Stop
}
foreach ($vmiFolder in $vmiFolders) {
    robocopy (Join-Path $vmiSource $vmiFolder) (Join-Path $vmiDestination $vmiFolder) /E /R:2 /W:1 /XJ /XD '__pycache__' '.pytest_cache' '.ipynb_checkpoints' '.venv' '.git' 'data_cache' /XF '.env*' 'kaggle.json' '*.pyc'
    if ($LASTEXITCODE -ge 8) { throw "Robocopy failed in $vmiFolder (exit $LASTEXITCODE)." }
}
```

Compare hashes on both sides of the copy with `Get-FileHash -Algorithm SHA256 -LiteralPath 'vmi_local.ipynb','paper/main.tex'`. For a saved study, also compare its `development/frozen.json`, evidence ZIP and key checkpoints. For interrupted runs, check that each copied checkpoint has its adjacent spec and matching manifests.

### Recreate the local environment

Install 64-bit Python 3.12 and a current NVIDIA driver on the new Windows PC. Open PowerShell at the copied project root and create the environment:

```powershell
py -3.12 -m venv .venv
nvidia-smi
```

Use the [official PyTorch installer selector](https://pytorch.org/get-started/locally/) to choose **Stable → Windows → Pip → Python → CUDA** for a driver-supported build. In the generated command, replace `pip` or `pip3` with `& .\.venv\Scripts\python.exe -m pip` so it installs into this environment. Install CUDA PyTorch before the other dependencies, then run:

```powershell
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt jupyterlab
& .\.venv\Scripts\python.exe -c 'import torch; assert torch.cuda.is_available(), (torch.__version__, torch.version.cuda); print(torch.cuda.get_device_name(0), torch.version.cuda)'
& .\.venv\Scripts\python.exe -m ipykernel install --user --name vmi-gpu --display-name 'VMI GPU (Python 3.12)'
& .\.venv\Scripts\jupyter-lab.exe
```

Open `vmi_local.ipynb` in JupyterLab and select **VMI GPU (Python 3.12)**. If the assertion fails, check the driver and the PyTorch build before training. If the terminal detects CUDA but the notebook does not, check which kernel/interpreter Jupyter selected. See [JupyterLab installation](https://jupyter.org/install) and [IPython kernel registration](https://ipython.readthedocs.io/en/stable/install/kernel_install.html).

The package identity hashes source file **bytes**, including line endings. Preserve them when copying. The current Windows revision changes checkpoint loading so CUDA random generator states are restored from CPU tensors. Existing October pilot checkpoints retain their historical source identity. Use a fresh workstation run directory and preserve those old results as engineering evidence. The local notebook imports `vmi/` directly and must be moved with it. See `scripts/build_local_notebook.py` if the notebook workflow itself needs changes.

The custom `research-paper-workflow` Codex skill is installed at `%USERPROFILE%\.codex\skills\research-paper-workflow\` on the original PC. If you want it on the new PC, install or copy its full directory (skill, guides, templates and scripts) into the destination Codex skills directory separately. The project code, notebook and this handoff run independently of that skill. The project's own writing guides travel in `Good_paper_instructions/`.

## 3. Objective and deliverables

Develop **Visual Market Intelligence: Price-Grounded Fusion for Intraday Market Prediction**, with a local Jupyter experiment notebook and an IEEE Access-format LaTeX draft. Preserve the executed notebook and its local evidence for incremental manuscript writing.

Primary artifacts: root `vmi_local.ipynb`, this `plan.md`, and `paper/main.tex`. Supporting package `vmi/` contains data, models, optimization, metrics, and staged orchestration; `tests/` covers scientific logic; `scripts/` builds notebooks and integrates checked evidence.

IEEE Access is the requested draft **format**, not a verified Q1 target selection or acceptance guarantee. Applied Soft Computing remains a possible venue, with fit/ranking/category/year still requiring confirmation. This is intraday research, not HFT/microstructure or live trading.

## 4. Novelty rationale and falsifiers

The supplied 2025 IEEE Access base paper already combines numerical history, ViT charts, HOG and temporal processing (DOI 10.1109/ACCESS.2025.3589063). Its Table 3 BSE ablation reports historical-only accuracy 95.45% versus 92.71% for the full model, under that particular setting. These are author-reported figures, not reproduced results or universal evidence against fusion. Label-reporting ambiguities in that paper are not treated as proven leakage.

Fin-MNAS (10.1016/j.asoc.2025.113581) searches fusion for chart, price and news inputs with redundancy control. TIC-FusionNet (10.1371/journal.pone.0333379) uses a context gate for candlestick/numerical fusion. DTMF-Net (10.1109/ACCESS.2026.3693953) uses diagnostic-conditioned gating for market/text inputs. SPPMFN (10.1109/ACCESS.2025.3593851) combines financial time series and visual encodings with self-supervised learning. Lin et al. (10.1002/for.70099) compare alternative chart representations. Zhou (ICAIF 2026, 10.1145/3858063.3858809) already tests paired renderings, consistency and numerical controls for volatility. See `research/reference-ledger.csv` and `research/literature_search_20261229.md` for evidence scope and exclusions. Keep novelty provisional.

The narrower proposed contribution is **joint conditioning of shared-source forecasting fusion on historical OHLC reconstruction fidelity and rendering disagreement**. Charts are deterministic encodings of numerical inputs, not independent new information.

Reject or narrow the contribution if gains vanish against explicit numerical geometry, stronger numerical capacity, two-view conventional fusion, held-out styles, or untouched instruments. Accurate reconstruction without better forecasting does not support the central claim. Costs may erase economic gains even when predictive metrics improve; retain that outcome.

Q1 is the submission ambition. The case depends on a credible paired gain on the locked test, evidence that the diagnostics contribute over an ordinary gate, and a clear account of whether the gain persists across folds, unseen assets, and unseen styles. Study scope may narrow if an effect is confined to one instrument or rendering.

## 5. Data and locked protocol

- Primary ETFs: SPY, QQQ, IWM, DIA, XLK, XLF, XLE, XLV, XLI, XLP.
- Transfer stocks: AAPL, MSFT, AMZN, JPM, XOM, JNJ, PG, KO, CAT, WMT. No fitting, selection, or threshold tuning on these stocks.
- Source: local SIP CSV/Parquet plus provenance, or authorized historical Alpaca SIP download using a private `.env`. The Alpaca path pins the official data endpoint, 15-minute SIP aggregation, split adjustment, and `asof=2025-12-31`. It uses explicit pagination, bounded retries and per-symbol/year hashed caches. No silent IEX/provider/frequency substitution or new purchases.
- Required columns: symbol, timezone-aware bar-start timestamp, open, high, low, close, volume. Metadata includes provider, feed, timeframe=15Min, raw/split adjustment, extraction time, license/permission note, and timestamp convention.
- Validate annual/instrument presence, OHLC order, duplicate timestamps, regular-session grid, DST, and early closes. Off-grid intraday timestamps fail. Missing bars split contiguous dependency segments; no fabricated bars or shortened-time horizons.
- Historical inputs may span sessions; target trades may not cross overnight. Fixed instruments are not a survivorship-free market-wide universe. Historical revised and adjusted data are not a point-in-time live-feed reconstruction.
- Final-study training: 2018-2023. Model selection: January-April 2024. Calibration: May-August 2024. Policy selection: September-December 2024. Final in-domain/transfer evaluation: 2025.
- Historical folds test 2022/2023/2024 separately: train 2018 through Y-2; use Y-1 selection/calibration/policy subdivisions; test Y. These are separate commands/notebook fold runs, not automatically completed by the main development stage.
- Each sample uses 64 bars with finite-support indicators. EMA20/50 have 256-bar exponential support, explicitly distinct from an infinite recursive EMA. RSI14 uses rolling mean gains/losses; volatility uses 20 log changes. Recompute inside each partition. The first eligible issue bar has 319 observed bars of dependency support; exclude all incomplete windows/labels.
- Available after completed bar t; enter O(t+2), exit C(t+5). Label log(C(t+5)/O(t+2)): up >0.001, down <-0.001, flat otherwise. All five future-index bars and their prices must exist in the same session. Output class order: down `0`, flat `1`, up `2`.

## 6. Model and transforms

Sixteen numerical channels: OHLCV, EMA20/50, RSI, clock sine/cosine, historical volatility, session-gap flag, body, upper/lower wick, range. Every chart value is also provided numerically.

Use a known-window price bound over OHLC+EMA values, with 5% padding; normalize all rendered price coordinates with that bound. Volume is log1p, scaled by its known-window maximum; RSI/100; geometry divided by window price scale. Fit further feature standardization on training-window occurrences only. Rendering uses pre-standardization numerical values.

Two charts per sample: RGB 192x256, 4 horizontal pixels/candle, price/EMA panel128 rows, volume32, RSI32. Styles0/1 differ in nuisance colours/background/stroke. Styles2/3 are held out and remain distinct at paired inference, avoiding artificially zero rendering disagreement.

- Numerical encoder: linear16->128, learned64-position embeddings, two pre-LN Transformer blocks, four heads, FF256, default ReLU. Both streams use zero-initialized learned positions.
- Visual encoder: separately crop panels, shared 3x3 convolutions channels3->16->32->32, strides(2,2),(2,2),(2,1), padding1, GELU. Mean vertical pooling per panel; concatenate96 channels, project128, learned positions, one Transformer block with default ReLU.
- Numeric-query/visual-key/value attention, four heads, positions +/-1. Decoder receives **pre-cross-attention visual tokens only**: LayerNorm, MLP128->64->4, GELU/sigmoid.
- Two normalized OHLC reconstructions xhat0/xhat1 and known target x produce e=(L1(xhat0-x)+L1(xhat1-x))/8 and d=L1(xhat0-xhat1)/4 per candle.
- Detach e/d only on the gate-conditioning path. r=exp[-(e+d)/0.05]. g=r*sigmoid(MLP[N,Cbar,q,e,d]), with q=current historical volatility/session-gap; MLP260->64->1. F=N+g*(Cbar-N); mean-pool, LayerNorm, linear3-class logits.
- Loss: fused CE +0.2 numerical CE +0.2 mean visual CE +0.1 mean token cosine distance +0.1 mean Smooth-L1 OHLC loss (beta0.1). No unsupported confidence, causal interpretation, or theoretical guarantee.
- Both renderings and decoder remain active at full-model inference. Single-view ablation renders/encodes only once; its internal duplicate has zero disagreement. Gate-specific regime removal leaves the fair numerical feature set unchanged.

## 7. Comparators, ablations, selection and statistics

Numerical: flattened-window XGBoost, two-layer LSTM, Transformer128, and a capacity-matched numerical Transformer (`numeric_wide`); explicit candle geometry included. The latter's width is chosen from multiples of four by parameter count only, within 2% of full VMI, never by validation or test performance. Report exact counts and widths. Derive training-majority predictions separately.

Visual/fusion: panel-CNN, small patch ViT from scratch, one-view concatenation, two-view concatenation, unrestricted cross-attention, equal-probability numerical-Transformer/chart-CNN ensemble, and a ViT-HOG-TFT-inspired IEEE adaptation with variable selection, LSTM recurrence, self-attention, and gated residual processing. The adaptation does not claim exact TFT/pretrained reproduction or compare directly against published daily-task scores.

The 14 ablations and sensitivity controls are defined in `vmi/config.py` and applied as `vmi_<name>`:

| Control | Change |
| --- | --- |
| `no_alignment` | Remove the ±1 local attention mask |
| `no_grounding_loss` | Drop the decoder loss and retain the gate descriptors. This is an untrained-decoder negative control |
| `no_error_gate`, `no_disagreement_gate` | Remove each descriptor separately from both gate conditioning paths |
| `no_consistency` | Drop the cross-render token consistency loss |
| `equal_gate` | Replace the learned sigmoid factor with 0.5 while retaining reliability |
| `no_regime` | Zero the gate's volatility and gap inputs and retain the full numerical feature set |
| `single_view` | Render and encode only the first view, duplicate its representation internally, and obtain zero disagreement |
| `no_reliability` | Zero both descriptors, retaining the grounding objective and learned gate |
| `no_visual_objectives` | Drop both grounding and consistency losses, with the untrained decoder still supplying gate diagnostics |
| `no_grounding_mechanism` | Drop the grounding objective and remove both reconstruction-derived gate descriptors |
| `shuffled` | Rotate charts across instruments with identical availability times. Record the shuffled fraction and singleton groups |
| `reliability_scale_0025`, `reliability_scale_0100` | Fix the reliability scale at 0.025 or 0.10 for sensitivity around the 0.05 main setting |

Four neural tuning trials: LR {1e-4,3e-4} x dropout {.1,.2}; seed17 during selection. XGBoost: depth{3,6} x rate{.03,.1}, 300 trees, subsample/colsample .8. Ablations inherit selected full-model settings. Strongest numerical and conventional-fusion controls are fixed using validation macro-F1.

Optimization defaults: AdamW, weight decay1e-4, cosine schedule, effective batch128/microbatch32, max20epochs, patience3, best validation checkpoint, gradient clip1, CUDA AMP only. Final seeds17/42/2025. Preserve failures/exclusions and checkpoint RNG/optimizer/scaler/scheduler identities. Source/data/config changes invalidate incompatible continuation.

Primary metric: mean seed-wise macro-F1, with all three labels included. Supplementary: MCC, accuracy, classwise F1/precision/recall, confusion, NLL, Brier, 10-bin ECE, risk-coverage, grounding MAE/order violations/gates, transfer and held-out-style degradation.

Paired moving-day bootstrap: 2000 draws; joint day resampling across instruments and seeds; primary5-day blocks, sensitivity20. Report mean-seed macro-F1 differences, percentile95% intervals, centered two-sided bootstrap p-values, and Holm adjustment for two primary comparator tests. No pseudo-independent bar t-tests.

Causal high-volatility strata use train-manifest90th percentile. Official event CSV needs session,event,source_url (Federal Reserve/BLS); missing events remain pending, with no date guessing or 2025 tuning.

## 8. Economic and efficiency evaluation

Long/cash, fixed equal capital slots, unlevered, no overnight positions. Issue anchors2,6,10,... imply nonoverlapping hourly entries4,8,12,...; missing eligible instrument slots stay cash. Require calibrated up probability >=threshold and greater than down/flat. Threshold grid .50-.75 step.05; validation-policy net return chooses among candidates with >=20% coverage. If none qualifies, abstain rather than relax the rule on test.

Costs1/5/10 basis points **per side**, five primary scenario; not measured costs. Trade return=(exit/entry)*(1-cost)/(1+cost)-1. Compound equal-instrument slot returns into daily returns. Report net return, daily Sharpe/Sortino with zero risk-free assumption, drawdown including starting equity1, eligible-anchor coverage, trades, and total capital turnover. No fills/liquidity/impact guarantees.

Record parameters, measured elapsed training time/peakGPU allocation, batch1 synchronized median/p95 latency with five warmups and30 measurements. Include transforms/rendering/transfer/full model; exclude source IO. Parameters are not physical energy or latency.

## 9. Run and resume locally

Open `vmi_local.ipynb` in the copied project. With `PROJECT_ROOT = "."`, start JupyterLab at that folder. If the notebook kernel starts elsewhere, set `PROJECT_ROOT` to the project's absolute path. Run all cells from the top. The default `smoke` stage uses synthetic data and requires no credentials. On the 4090, verify both the CPU fixture and `smoke/cuda_check.json` pass. The CUDA check runs a VMI forward/backward update at the configured microbatch. Real stages require CUDA and report the device, PyTorch build, source hash, output path, and free disk space.

Start with `MICRO_BATCH = 32`, effective batch size 128, and zero DataLoader workers for the Windows notebook. Keep the project and output directories on an SSD if available. PyTorch models use CUDA with AMP training. XGBoost, chart rendering and HOG extraction still use CPU. A capped pilot will show whether training is compute- or input-bound. Measure memory and time before estimating the full study. If batch 32 runs out of memory, test 16 using a fresh `RUN_DIR` before freezing development. Preserve the chosen microbatch and software environment from development through final. During long jobs, keep the PC awake, the Jupyter server running, and one kernel writing to the selected `RUN_DIR`.

### Route A. Alpaca SIP download

Enable Internet for data retrieval. Recreate a private `.env` file in the project folder on the new PC in a local text editor. Use the actual key values there. The account previously worked for the SPY/QQQ pilot. Confirm that it still has access to the needed historical SIP coverage and that your use complies with the provider's terms.

```dotenv
ALPACA_API_KEY="replace locally with your key"
ALPACA_SECRET_KEY="replace locally with your secret"
```

The direct download route requires no separate dataset transfer. Set:

```python
STAGE = "pilot"
DATA_SOURCE = "alpaca"
DATA_PATH = ""
METADATA_PATH = ""
HISTORICAL_FOLD = None
RUN_DIR = "outputs/workstation_study"
ALPACA_ENV_FILE = ".env"
ALPACA_LICENSE_NOTE = "REPLACE WITH YOUR ACTUAL PERMITTED USE AND RESTRICTIONS"
```

The downloader uses its fixed market-data endpoint. Keep credentials out of notebooks, JSON, prompts, archives and logs. Cache files persist inside the stage's output directory. Pilot and study outputs have separate caches by default.

### Route B. Use local bar files

Set `DATA_SOURCE = "upload"`, `DATA_PATH` to the local CSV/Parquet file or a directory containing only the intended bar files, and `METADATA_PATH` to the actual provenance JSON. Paths can be relative to the project or absolute, for example `data/development/bars.parquet` or `E:/private-market-data/development/bars.parquet`. Metadata must include `provider`, `feed: sip`, `timeframe: 15Min`, `adjustment: raw` or `split`, `extracted_at`, `license`, and `timestamp_convention: bar_start_utc`. Use the actual extraction time, adjustment policy and license restrictions. Keep development data separate from 2025. For final, select a copy containing the same pre-2025 primary data plus the required 2025 additions under the same provider and policy.

### Stage order and acceptance checks

| Step | Settings | Evidence to inspect before proceeding |
| --- | --- | --- |
| 1. Smoke | `STAGE = "smoke"`, `HISTORICAL_FOLD = None` | Check `smoke/smoke.json`, `smoke/cuda_check.json`, and the same-history chart pair. |
| 2. GPU pilot | `STAGE = "pilot"`, `HISTORICAL_FOLD = None` | SPY/QQQ 2018–2024, cap 256 eligible samples per partition and two epochs by default. `pilot/pilot.json` should report 26 jobs and zero failures. Review `pilot/*/runtime.json`, training histories, per-model predictions, coverage and GPU/AMP actually used. Check finite gradients, AMP skips, throughput, peak memory, checkpoint recovery and rendering. Save the first timing, restart the kernel and rerun the same pilot config to confirm compatible recovery, with weights unchanged. |
| 3. Development | `STAGE = "development"`, `HISTORICAL_FOLD = None` | Full uncapped primary universe through 2024. Review data-quality and split manifests, four-trial model selection, calibration, and policy. Confirm `development/choices.json`, `development/frozen.json`, `development/identity.json`, `development/scaler.pkl`, selected specs and weights, and saved validation predictions. |
| 4–6. Historical folds | Keep `STAGE = "development"` and the same `RUN_DIR`. Set `HISTORICAL_FOLD = 2022`, `2023`, then `2024` in separate runs | Confirm `historical/<year>/choices.json`, identity and `test_manifest.csv`. Check each model's `test/predictions.csv` and `test/metrics.json` against that manifest. `choices.json` is written before held-out evaluation. |
| 7. Locked final | `STAGE = "final"`, `HISTORICAL_FOLD = None`, same `RUN_DIR` | Only proceed on explicit final authorization. The notebook and runner check the freeze and recompute held-out metrics before acquisition. Review the complete three-seed 2025 test/transfer matrix, held-out renderings, predictions, comparison intervals, and economics. |
| Export only | `STAGE = "export"`, `HISTORICAL_FOLD = None` | Repackage the saved `RUN_DIR` as `vmi_evidence.zip`. Each completed stage also exports evidence. |

Preserve the full `RUN_DIR` for continuation. It includes checkpoints, scalers, optimizer state, per-trial specs, manifests and any authorized cache. Smoke and pilot use sibling directories with `_smoke` and `_pilot` suffixes. Preserve a private backup of the executed notebook and the output tree after major stages. The compact evidence ZIP omits `.pt`, `.pkl` and `data_cache`. Resume from the full directory with compatible code and data. Load only trusted checkpoints/scalers from your own runs.

The notebook reads the freeze at `RUN_DIR/development/frozen.json`. Keep it read-only as evidence. If the source or historical-data hash changed, restore the exact original files for the same experiment or start a new run and regenerate affected evidence before final. Keep the same feed and adjustment policy across stages. After a restart or interruption, rerun the same stage and settings with the existing `RUN_DIR`. Checkpoint recovery starts at the last committed epoch. Capture environment changes that may affect training.

The default final `summary.csv` should contain 162 rows: 27 methods (12 named models including XGBoost and the ensemble, 14 VMI controls, and the majority baseline) × three seeds × two splits. Held-out renderings are stored separately. Fold evaluations in the current code run the selected main models at seed 17. The full ablation and repeated-seed matrix is specified for the final study.

### Operational issues already encountered

- Empty `DATA_PATH` in file mode means real bars were not selected. Configure `.env` for Route A or select the correct local files for Route B.
- CUDA unavailable means the selected Jupyter kernel cannot use the GPU. Check `nvidia-smi`, the PyTorch build and the kernel before retrying. After switching kernels or settings, run from the top.
- SIP access failures, coverage holes, out-of-window records or file/hash mismatches require checking the original access, input and run identifiers. Retain the failure artifacts. No IEX fallback, test-set tuning or manual edits to freeze/checkpoint bindings.
- If storage/memory/time is insufficient, keep partial outputs and measure the bottleneck. Address operational changes and verify compatibility before resuming. If you must change the model matrix, effective optimization schedule, data, or training semantics, record why, review the comparison design, and use a fresh freeze before opening 2025.

## 10. Evidence review and manuscript milestones

**Before full development:** review the GPU pilot. Inspect full-universe coverage when the ten ETFs are acquired. Prepare the optional `EVENT_PATH` CSV with `session,event,source_url` and independently check dates against Federal Reserve and BLS sources before event reporting. `EVENT_PATH` may remain empty for pilot. Capture model counts, environment, elapsed times and data issues in `research/validation.md` or an evidence report referenced here. Keep the old outputs intact.

**During development, before opening 2025:** test whether the reliability gate changes actual predictions. The runner now writes the same-checkpoint gate intervention to `development/mechanism.json` before freezing the selection. See §13. On January–April 2024 validation, compare the same trained checkpoint's fused head with the usual feature mix and with `g=0` (feed only `N` through that same head). Using the auxiliary `numeric_head` would change the classifier and confound this diagnostic. Compare probabilities, class flips, and paired score or loss differences by reliability/gate band, with bands and metrics specified on development data. Include the `no_reliability` learned gate and the strongest conventional two-view comparator to distinguish fidelity effects from capacity or two views. If the chart is effectively unused or contributes only in a narrow setting, record that and decide whether to revise the mechanism **before** locked testing. Record any change with a new source/config identity and rerun affected selection/folds. Preserve negative and inconclusive runs.

**After each experiment batch:** record its exact notebook version, source/data/freeze identifiers, setting values, execution environment, splits, per-seed coverage and failures. Retain the raw evidence. Reconcile models, seeds, sample keys, probabilities, stored metrics, economics at every cost, and statistical comparisons against the predictions. Check historical folds, test and transfer separately. Report per-seed and relevant per-asset effects alongside aggregate paired intervals. Separate seed standard deviation from dependence-aware confidence intervals. Keep pilot results and literature's reported scores separate from full-study tables.

**Final numerical integration:** for a complete real-data run, extract the compact archive into a trusted evidence folder containing `provenance.json`, `development/`, `historical/`, and `final/`. Verify the freeze, all expected `summary.csv` rows, `test_manifest.csv` and `transfer_manifest.csv`, matching prediction keys, and `primary_comparisons.json`. From project root run:

```powershell
& .\.venv\Scripts\python.exe scripts/integrate_results.py 'outputs/workstation_study'
```

The integration script writes `paper/generated/measured_comparison.tex` with data and vector outputs alongside it after basic reconciliation. It does not independently validate all statistics, economics or venue claims. Update `research/claim-evidence-register.csv` and revise results tables, then discussion/limitations, then conclusion and abstract. Reconcile the rerun protocol with `paper/sections/protocol.tex`. The old `experiments.tex` is inactive and overlaps Methodology. Keep author-reported source numbers distinct from controlled reruns. Leave unresolved findings marked pending or inconclusive.

**Manuscript continuity.** Use `paper/main.tex`, `paper/README.md` and §12. The current draft ends at Methodology, followed by references. Only the recovered archive contains the earlier draft in this checkout. Keep the local manuscript and evidence files when migrating because Git ignores both directories. Before submission obtain author identities, affiliations, biographies, funding, competing interests, access declarations and an author-approved AI-use disclosure. Recheck journal instructions, notices and the nearest literature. Verify any proposed quartile separately.

**Build.** Follow `paper/README.md` for pdfLaTeX, BibTeX and the three TikZ exports. Use `paper/vmi_draft.pdf` for review. The old SVG generator targets the archived figures. The historical 11 October PDF remains in `vmi_project.zip`.

## 11. Verification history and continuation log

| Milestone | Recorded outcome | Evidence |
| --- | --- | --- |
| October notebook setup repairs | Blank upload paths now fail at input preflight. Explicit settings, dependency ordering, repeated setup, and stale-settings guards cover the reported Kaggle errors. The failed Kaggle attempts stopped before training | `tests/test_input_preflight.py`, `tests/test_notebook_setup.py`, `research/validation.md` |
| 27 October engineering hardening | 76 passing tests in the recorded suite. Atomic checkpoint/result writes, identity checks and CPU epoch-boundary resume equivalence checked. Coverage includes timestamp and causal split logic, alignment/decoder/gate paths, metric, economics and export logic. The expanded `r5` fixture failed on ensemble style routing; fixed and rerun as `r6` | `research/validation.md`, `research/pilot_report_20261027.md`, `outputs/local_pilot_20261027_r5/`, `outputs/local_pilot_20261027_r6/engineering/recovery_verification.json` |
| 27 October real-data CPU pilot | SPY/QQQ SIP 2018–2024, 256 eligible samples per partition, two capped epochs, 26/26 jobs, 395.40 s. One missing SPY bar on 12 August 2019. 2025 was not requested. Recovery took 130.96 s, with 53 weight files unchanged. Prediction reconciliation ran both times, and the recovery check did not compare their file hashes | `outputs/local_market_pilot_20261027_r1/` (`data_quality.json`, `coverage_by_session.csv`, `pilot/pilot.json`, `pilot/recovery_verification.json`, `vmi_evidence.zip`) |
| Pilot gate behavior | Median per-window gate near 0.036 after two capped epochs; sensitivity controls near 0.008 at 0.025 and 0.102 at 0.10. Mean historical OHLC reconstruction error near 0.195. These are engineering diagnostics. The value of the gate for unseen forecasts remains open | `research/pilot_report_20261027.md`, `outputs/local_market_pilot_20261027_r1/pilot/` |
| 17 December handoff | Local Jupyter workflow delivered for the 4090 workstation. All 76 existing tests and the full CPU notebook smoke passed on the source PC. CPU-only real-stage refusal was checked. The CUDA/AMP check and real-data GPU pilot remain pending on the destination | `vmi_local.ipynb`, `outputs/local_notebook_validation/vmi_local_smoke_executed.ipynb`, §2 setup, §9 settings |

Append one entry after each new milestone so another PC or chat can resume. Record date/stage, executed notebook path, hashes, data range and eligibility checks, environment, completed and failed routes, preserved output location, effect on prior evidence, and next action. For unresolved items state the missing artifact or decision. Continue from the last verified stage.

Current authorization covers this private research study, local verification and experiments, and draft preparation. Paid purchases, public redistribution, publication/submission, author contact and live trading require separate authorization.

## 12. Manuscript revision and code reconciliation — 29 December 2026

**Source recovery.** The ignored manuscript and research folders were absent, as were the supplied PDF and October 27 revision. Only `paper/` and `research/` were restored from the October 11 snapshot in `vmi_project.zip`. No archived program or notebook replaced a live one. All seven original keys and the four later competitors named here are in the 40-paper ledger. The public author copy matches the base DOI (see the search record). If the later draft or supplied PDF becomes available, compare it separately before merging.

**Evidence boundary.** Static review at Git revision `f2df9837dd6eabb37a4d41e6da34c6302551de70`, package fingerprint `79b14b6d20df61a8419e4001926d45b2a0f64c6c660fa1d6534f0713be6947f3` under the runner's hash rule. No notebook or experiment executed. Prior pilot outcomes recorded above could not be revalidated from this checkout. No market data were accessed. The 2025 sets remain locked.

| Issue | Source and decision |
| --- | --- |
| Activations | In `vmi/models.py` both Transformer encoders omit the activation argument. Section 6 and the draft now use [default ReLU](https://docs.pytorch.org/docs/stable/generated/torch.nn.TransformerEncoderLayer.html), correcting GELU. Convolutions, decoder and gate retain GELU. Position tensors start at zero. |
| Warm-up and scale | `vmi/data.py` starts origins at zero-based 318 per segment. Observation 319 is the earliest possible issue, conditional on five future bars in that session. Normalize before rendering, fit the scaler on repeated training-window rows and use unstandardized final volatility and session change for the gate. |
| Locality and styles | Cross-attention limits selected indices. Each encoder already sees the full history. During training dropout also affects disagreement. Single-view duplicates decoded prices and tokens, with separate attention calls. Held-out styles change palettes within one renderer. Only style 1 thickens wicks and EMAs. |
| Parameter check | Layer arithmetic gives 275328 temporal + 167424 visual + 8772 decoder + 66048 attention + 16769 gate + 1417 heads = 535758. Numerical count 16w² + 233w + 515 is nearest at w=176 with 537139. Confirm these analytical counts against future runtime artifacts. |
| Comparators | In `vmi/runner.py` the ordinary unrestricted attention comparator uses one view. Two-view concatenation averages visual tokens. The no-alignment control retains both views. The adaptation has variable selection, recurrence, attention and gated residual processing. It is not an exact replication. |
| Freeze and reruns | Development stores seed-17 decisions. Final fits repeat early stopping, calibration and policy selection per model and seed on their designated 2024 slices. Decisions then stay fixed for test, transfer and alternate styles. The notebook verifies more fold artifacts than the runner's choices-file check. The final comparison loop fixes 5 and 20 days regardless of the single block setting. |
| Controls | All 14 controls are in Table 3. Dropping grounding alone leaves an untrained decoder. Rotation retains original numerical targets. Threshold equality qualifies, but ties with another class fail. No feasible threshold means no trading report. |
| Still planned | The same-checkpoint intervention in §10 remains absent. Specify bands and compare the same fused head at zero gate on development data. Window-level outputs do not supply per-candle intervention evidence. Summarize singleton groups, seed dispersion and paired style changes after execution. Event analysis needs a verified calendar. Confirm counts, coverage, timing and costs from future artifacts. |

**Delivery.** See `paper/vmi_draft.pdf`, editable sources in `paper/`, `research/requirements-audit.md`, `research/literature_search_20261229.md` and `research/reference-audit/`. PDF SHA-256 is `71d8de30bfef0d1366135bd7f4acb977c8fcb2951179682efc87c10ddae73db4`. MiKTeX pdfLaTeX and BibTeX produced eight pages with the original IEEE Access class and fonts. The 40 DOI destinations match. The prior experiment and results inputs remain inactive. Reconcile their older pre-pilot, bibliography and Kaggle wording before later integration. The next experimental milestone remains local CUDA preflight and pilot under separate execution instructions.

## 13. RTX 4090 execution and open dependency — 29 December 2026

This supersedes the execution status and outstanding implementation notes in §12. The request used an unfilled stage placeholder, then asked for the whole study with improvements. We followed the stage order in §9 using one new kernel per invocation and retained the explicit lock on final. No checkpoint, real bar cache, private `.env` or configured VMI kernel was present in the original checkout. We created the local `.venv` and registered `vmi-gpu`. See [package versions](results/workstation_20261229/packages.txt) and [aggregate evidence](results/workstation_20261229/README.md).

**Identity and machine.** Git base `f2df9837dd6eabb37a4d41e6da34c6302551de70`. Notebook SHA-256 `939f3e65cb7bd4b8d961d8bdd7b6f2bf693cb0d295dae331ca7e26c931531e4b`. Current package SHA-256 `942b1180ba9d3302d93f7743eacfdaee17bf9b8d373dbf4fa398e1ab5c26a3cd` under the existing file-byte hash rule. Windows 11, RTX 4090 (24,564 MiB, driver 610.88), Python 3.12.16, PyTorch 2.11.0+cu128, CUDA 12.8. Microbatch 32, effective 128, loader workers 0, AMP initial scale 1,024. Preserve line endings and use the same software stack when restoring. The kernel reads credentials privately. Only the historical market-data endpoint is used. The additional trading endpoint setting is ignored.

| Evidence under `outputs/` | Outcome and interpretation |
| --- | --- |
| `notebooks/20261229T113953905415Z_smoke/` | Original package from §12. CPU and CUDA passed in 29.57 s. Original tree saved under `original_output/`. |
| `notebooks/20261229T114849051626Z_smoke/`, `workstation_study_smoke/` | Revised source passed in 8.99 s. Both runs peaked at 217,764,352 allocated GPU bytes. Inspected two renderings of the same generated history. Smoke used seed 42 generated bars in Jan–Mar 2023 and seed 17 model initialization. |
| `notebooks/20261229T114858901535Z_pilot/` | CUDA check succeeded. Cell 3 failed with FileNotFoundError for the private project-root `.env` after 6.73 s. No HTTP request, market data identity, training time, memory measurement or eligible market checkpoint. The notebook and error remain in `executed.ipynb`. |
| `workstation_engineering_01/` | Intermediate source `0ce32cd255074c155b64f8d1cad1592904e9dd4b81f431a3d911a926bb0fc03a`. Synthetic matrix and recovery passed in 49.31 s and 15.43 s. Earlier source, excluded from current evidence. |
| `workstation_engineering_02/` | Current source, explicit synthetic fixture via `scripts/run_local_pilot.py`. Initial 49.61 s, recovery 15.39 s, peak 270,955,520 bytes. The first shell sequence returned nonzero after the complete report and before recovery. We preserved the first ZIP, independently reconciled the artifacts, then ran recovery and audit separately. All 26 jobs passed, 96 finite updates, zero AMP skips. All 53 weight hashes and modification times and 100 prediction hashes were unchanged. See `first.json`, `second.json`, `engineering/recovery_verification.json` and [split hashes](results/workstation_20261229/engineering.json). |
| `notebooks/engineering_cache_test.ipynb`, `engineering_cache_test/verification.json` | Cached and uncached tensors matched on 544 synthetic examples including two views and HOG with multiprocess preparation. 15.67 s, 150,995,968 peak allocated bytes. |

**Implementation decisions before any market access.** We store lossless palette indices, unstandardized normalized windows and optional HOG in the local data cache. Split and feature identities, software versions and hashes protect reuse. Scaling and pairing still apply per example. The bootstrap groups counts by day and seed before resampling. A regression test matches direct row resampling. The price download now ends within each requested year. CSV recovery retains binary float precision. The prediction path uses double precision for probability conversion. Confidence bins are left closed, including 1 in the last bin. Peak GPU allocation excludes driver and other process memory. The engineering matrix confirmed 535,758 parameters for VMI and 537,139 for the wider numerical model.

**Mechanism and freeze.** For the selected seed-17 checkpoint compare raw probabilities, total variation, class flips, macro-F1, NLL and Brier on January–April 2024 with the learned gate and with zero gate through the same classifier. Group by mean gate in [0,.01), [.01,.05), [.05,.15), [.15,1]. Report counts and empty bands. Include separately fitted no-reliability VMI at selected VMI settings and the selected two-view concatenation control. These are descriptive selection results. The development freeze hashes the scaler, choices, identity, mechanism report, selected specs and weights. Before final acquisition `vmi/verification.py` verifies the protocol, all three fold identities and manifest hashes, recomputes labels, reconciles all 36 held-out prediction sets, recomputes metrics, risk and applicable backtests and writes `before_final_verification.json` on success. A mock layout passed and then blocked altered metrics and missing predictions. No actual fold has been verified. The suite passed 83 tests in 16.34 s with 15 single-class fixture warnings. Event strata still need a verified calendar. Style and seed summaries and the empirical analysis await real runs.

**Next action.** Once the private keys are available at the project root, confirm historical SIP access with a pre-2025 query. Run the commands below separately, reviewing the first results before the recovery run. Keep the original output tree and notebook records. No real data can be inferred from the synthetic report.

```powershell
.venv\Scripts\python scripts/execute_local.py pilot
.venv\Scripts\python scripts/audit_local_pilot.py outputs/workstation_study_pilot/pilot outputs/workstation_study_pilot/first.json
.venv\Scripts\python scripts/execute_local.py pilot
.venv\Scripts\python scripts/audit_local_pilot.py outputs/workstation_study_pilot/pilot outputs/workstation_study_pilot/second.json --baseline outputs/workstation_study_pilot/first.json
```

After acceptance, use `scripts/execute_local.py development` and inspect the gate diagnostic and freeze. Then use `development --fold 2022`, `development --fold 2023` and `development --fold 2024` separately under the same Python interpreter and `outputs/workstation_study`. Verify the actual evidence before any explicit final request is acted on. Preserve negative results. Any backtest uses the pre-test policy with 1, 5 and 10 basis points per side. Do not make orders or upload licensed observations, price-bearing predictions or credentials.

**Manuscript.** `paper/vmi_draft.pdf`, SHA-256 `05d878fa743e7eb0b1e681b13ecef3a176af3a1f4cd0500d4a72b64f1ca06f47`. Nine pages with 40 cited references, three vector figures and separate implementation checks. No empirical market results, economic conclusions or ranking claim. MiKTeX and BibTeX succeeded. Template title/header box diagnostics remain.

## 14. Authorized SIP study — 29 December 2026

The user supplied the local credential file and explicitly requested final after the freeze and all three held-out folds are verified. Request only market-data bars. Keep credentials, price-bearing records and raw model artifacts private. The same notebook, package hashes, RTX 4090, kernel and settings as §13 apply. A CUDA operation and a 2024 SPY SIP request passed (HTTP 200, three bars). No trading endpoint was used.

**Pilot evidence.** [Machine-readable summary](results/market_study/pilot.json). The SPY and QQQ 2018–2024 SIP download returned 220,449 bars, with all 91,212 scheduled bars present and 129,237 off-session bars excluded. The old CPU handoff listed one fewer scheduled observation. Do not combine the two vintages. The new data identity is `91a8e202c46ca3aa543bd56d20bf919340cfba857f36eadc7941698257496ef8`. Source identity is `942b1180ba9d3302d93f7743eacfdaee17bf9b8d373dbf4fa398e1ab5c26a3cd`. The new study began at commit `8208962815270061a554f3f4f30f7af50c2dec93`.

- First pass in `outputs/notebooks/20261229T120218690338Z_pilot/`, including `executed.ipynb`, source, settings and a full copy of the initial output. Notebook 179.13 s, pilot matrix 48.31 s. All 26 jobs, 96 finite optimizer updates, no AMP skips and peak 270,955,520 bytes allocated. Microbatch 32, effective batch 128, two epochs and 256 examples per partition. The shuffled pairing changed every training pair.
- Recovery in `outputs/notebooks/20261229T120536241732Z_pilot/` and `outputs/workstation_study_pilot/`. New kernel, 25.32 s including startup and export, 13.01 s for the matrix. The audits `first.json` and `second.json` matched all 53 weights and modification times and all 100 prediction files. Both audits recomputed metrics. No pilot forecasts enter the study results.
- Development started at 12:06:10 UTC in `outputs/notebooks/20261229T120610266375Z_development/`. Run directory `outputs/workstation_study`. The first 14 symbol-year files were copied from the verified pilot cache with hash checks. The other 56 development slices come from the same endpoint. Command `.venv\Scripts\python -u scripts/continue_study.py --include-final`. Logs `outputs/study01.log`, `outputs/study01.err` and `outputs/workstation_progress/latest.json`. Check live processes before restarting. A fresh kernel opens for each stage. If interrupted, retain all inputs, completed stage markers and compatible epoch checkpoints.
- After development, verify validation keys, all trained specifications, data hashes and the selected model diagnostics. Preserve the planned method even for weak or negative gate effects. Do not optimize the model in response to historical or locked results. Evaluate 2022, 2023 and 2024 in order. Recompute all 36 model-year reports before 2025 retrieval. After final, run `scripts/reconcile_study.py` to audit all standard and alternate-style predictions, economics and paired comparisons. Publish aggregate evidence only. Optional event strata remain excluded because no independently verified calendar was supplied.

**Next step.** Monitor development and each subsequent stage, then update the manuscript and commit the verified aggregate results. No holdout result has been inferred from pilot evidence.

## 15. Power-loss recovery — 29 December 2026

**Resume after a shutdown.** From the project root on this workstation, with the original private environment file, kernel and trusted output tree in place, run the following once if the prior process has exited. When working through Codex, the agent performs this step. No automatic launch on Windows login is configured.

```powershell
$env:PYTHONMALLOC='malloc'
$env:PYTHONFAULTHANDLER='1'
.venv\Scripts\python -u scripts/resume_workstation.py --include-final
```

The user explicitly authorized final, conditional on verification. The restart command checks for a live training process, verifies the latest backup, restores missing files without overwriting newer work, checks the original data and source identities, reads the last and best model files, checks optimizer history and starts the backup watcher. Incompatible or corrupted checkpoint pairs require review of the previous valid index before restart. Do not discard the current output tree. The runner rechecks completed stages and resumes interrupted model fits at the last saved epoch. It may repeat validation, calibration, policy selection, inference, export or the unfinished part of an epoch. XGBoost resumes at saved trial or model boundaries. The dashboard command is `.venv\Scripts\python scripts/study_status.py`.

**Local copies.** Native checkpoints include best and latest model, optimizer, scheduler, loss scaler, random generators and training history. The additional watcher checks for changed files every 15 seconds while the study process is alive. Data and versions stay local in `outputs/recovery/objects`, `outputs/recovery/index` and `outputs/recovery/status.json`. Completed snapshots contain the study, pilot, stage records, executed notebook saves, source snapshots, manifests, data slices, metrics, model files and scalers. Identical contents share one object. Temporary files, environment secrets, generated ZIPs and regenerable memory-mapped arrays are excluded. Power loss can interrupt an unsaved step. These are same-drive backups. They cannot protect against disk failure. Verify the latest complete snapshot with `.venv\Scripts\python scripts/recovery_store.py --verify`.

The first drill restored 1,284 files from 757 unique objects into an isolated directory, checked hashes and validated all 26 current study checkpoint pairs covering 202 epochs, including optimizer and generator state. See `outputs/recovery/restore_test.json`. A second snapshot tracked the next committed epoch while training continued. Live processes on the initial run were 27256 for the study and a separate watcher launched with `scripts/recovery_store.py --watch 27256`. Never reuse an old process ID after restart.

**Independent data audit.** `scripts/verify_development_inputs.py` checked the original 70 input hashes, session grid, partition boundaries and synchronized 10-ETF timestamps, then matched all entry and exit prices and labels by instrument and timestamp to observed bars. 456,060 regular bars out of 851,643, with 357,690 eligible windows across fit, selection, calibration and policy. SHA-256 for the primary history is `5443896ff9501df3cf878c620d6dd3f9549b6d2ad1d3e7d71ebcecc3453fc38c`. Aggregate details in [the development audit](results/market_study/development_inputs.json). The independent check used the development provenance before the final extension.

## 16. Development freeze and restart evidence — 30 December 2026 local time

Development made 41 neural fits (330 epochs) plus the four tree trials. The first kernel exited after producing validation outputs, before creating the freeze. A second invocation failed with a native Windows access violation during an XGBoost feature transformation within the scikit-learn validation path. The underlying cause is unresolved. The third kernel completed after setting the process-local Python allocator to malloc and enabling crash traces. The package, training configuration and inputs were unchanged. Before and after restart, SHA-256 values matched for all 154 checked files (PyTorch states, model histories, CSV outputs, model.json, choices and scaler). The first snapshot for this comparison is outputs/recovery/index/20261229T221851103043Z.json.

The original failure and two recovery attempts are in outputs/notebooks/ under 20261229T120610266375Z_development, 20261229T222651986157Z_development and 20261229T223039172149Z_development. Execution logs are outputs/study01, study02 and study03 with .log and .err suffixes. The current launch is study03. Use §15 for any subsequent restart. Check the status of existing processes first.

Freeze dbe017c859037d23dd8aa3599250fb30649c133ddc0e4acb697bfb2e4daf39c4 verified against weights, selection, source and scaler. LSTM and one-view concatenation were selected. The gate changed 3.66% of the 14,850 development decisions relative to zero gate with the same head. The separately trained no-reliability model scored slightly higher than full VMI on those same selection labels. Retain the prespecified mechanism and all controls. No trading threshold qualified for the 12 seed-17 development methods. These are development diagnostics only. The 2022 historical notebook started at 22:33:34 UTC on 29 December. No locked testing until all historical predictions and metrics pass verification.

## 17. Historical folds and recovery — 30 December 2026

The 2022 fold passed the 12-model audit with 50,010 held-out forecasts per method. The 2023 fold was interrupted during the first IEEE adaptation trial when the PC rebooted. The last snapshot contained 1,955 files. The restart revalidated the freeze and 2022, reproduced the three recorded epochs verbatim and completed epoch four. Notebook directories 20261230T041723682501Z_2023 and 20261230T092844465213Z_2023 preserve these executions.

After all 40 neural fits for 2023, another native Windows access violation occurred in the per-window StandardScaler input validation path for XGBoost. The failure trace in outputs/study04.err matched the scaling path in study02. The allocator change alone did not resolve this problem. Keep the original base package and development freeze. Starting with the 2023 replay, the executed notebook explicitly enables a separate adapter, scripts/xgb_batches.py. This groups 512 windows per StandardScaler.transform call, using the fitted scaler and original feature order. It checks every result against float32 arithmetic. The first independent cross-check detected a precision mismatch in the check itself, resolved by casting mean and scale to float32 before arithmetic, as in the installed scaler. The per-window reference process also encountered an access violation on one try. With the default allocator, scripts/check_xgb_batches.py verified bitwise equality for all 51,210,240 feature values and reproduced all 150,030 saved class probabilities on the 2022 fold. No score or outcome was used to select the implementation. See results/market_study/xgb_equivalence.json and outputs/xgb_check*.log. The separate adapter SHA-256 is 90dba2c4e10e62e8e5cbb476b12a7118c4a0337631bc92d7adc2a7421ef02be5. It is additional to the base package fingerprint, recorded in each affected notebook directory. No model, tuning, input series, label or selection rule changed. Study05 uses the recovery launcher in §15.

## 18. Final authorization and samples

Study05 completed the 2023 and 2024 folds (executions 20261230T120828794574Z_2023 and 20261230T122125383732Z_2024). The 2022 run was 20261229T223334889326Z_2022. All 36 historical reports passed independent label, sample, probability, metric and economic checks before the first 2025 request. See outputs/workstation_study/before_final_verification.json and outputs/study05.log. At 19:54:30 UTC on 30 December 2026 the runner recorded the verified freeze dbe017c859037d23dd8aa3599250fb30649c133ddc0e4acb697bfb2e4daf39c4 and opened the authorized final notebook 20261230T195430590620Z_final. The base history remained identical. No tuning against 2025 is permitted. All 90 symbol-year data slices remain private.

On the full cache, scripts/check_heldout_inputs.py reconstructed the calendar eligibility set and verified every historical and final issue time, entry open, exit close and class. All scheduled slots were present. Historical test counts were 50,010, 49,680 and 49,980 forecasts per model. For 2025 there were 49,560 forecasts in each of the two universes. See results/market_study/heldout_inputs.json. The main study comparison, interpretation and reporting must await all seeds.

## 19. Paused by user — 31 December 2026 at 16:04 local

Study05 is deliberately suspended. Do not continue until requested. 194/233 neural fits complete (33/72 final), 1,570 saved epochs. Final VMI seed 42, epoch 2 persisted and checked against recovery hashes. Epoch 3 is in memory. The watcher is separate. On an explicit resume request, first inspect outputs/workstation_progress/paused.json and verify both process IDs, creation times, commands, project directory and suspended state. If still present, use psutil to resume the kernel then its runner, and verify a new epoch. If the PC rebooted and both processes are gone, follow §15 to recover from disk. Never run two launchers. Archive the pause marker after resuming. Final reconciliation, manuscript completion and GitHub push are still pending.

## 20. Resumed after restart, 31 December 2026

The user requested resumption after a reboot. Study06 started at 10:10 UTC using the recovery command in section 15. The prior kernel and runner were gone. All 2,268 unique objects in the 2,940-file recovery snapshot passed verification. No file needed restoration. The launcher rechecked the cached inputs, development freeze, and all 36 historical reports. The final notebook resumed at 10:12:49 UTC in the vmi-gpu kernel with the same settings and output directory. See outputs/notebooks/20261231T101249769539Z_final, outputs/study06.log, outputs/study06.err and outputs/workstation_progress/resumed-20261231.json. The watcher resumed incremental snapshots. Partial work in epoch 3 did not survive the reboot. Check the next saved epoch against the first two records, then monitor the remaining fits, reconcile, complete the manuscript and publish the permitted results.

At 10:44 UTC the first two seed-42 VMI history entries were identical to the saved pre-restart records. Epochs 3 and 4 completed with the recovered state. The fit ended under the frozen stopping rule, wrote its four evaluation panels and advanced to XGBoost. The recovery snapshot recorded no errors.


## 21. Study completion and reporting, 1 January 2027

The notebook 20261231T101249769539Z_final completed at 23:00:26 UTC on 31 December. Study06 finished reconciliation at 23:01:07 UTC (05:01 local time on 1 January). The final watcher snapshot has 3,575 files and 2,879 verified unique objects. Keep the local executed notebooks and outputs/workstation_study including vmi_evidence.zip, price-bearing forecasts, caches and weights intact. Recovery remains under outputs/recovery. The source, original notebook, adapter, data and per-execution identities appear in results/market_study/execution.json and verification.json. The last provenance timestamp reflects the cache replay. Original retrieval took place on 29 and 30 December UTC.

All 233 neural fits and 1,819 epochs completed. The recorded epoch time was 54.57 hours including validation. Peak allocated tensor memory was 258.4 MiB. Mixed precision skipped 289 updates alongside 3,655,201 finite updates. All 36 historical panels, 162 standard final panels, 132 alternate panels and four paired inference records reconciled. The separate scripts/integrate_results.py cross-check also matched all 162 standard panels. Its legacy plots remain inactive. Use scripts/paper_tables.py for the active figures and tables. The test suite passed 88 tests with 15 single-class metric warnings.

ETF macro-F1 averaged 0.39669 for VMI, 0.39238 for the LSTM and 0.39623 for concatenation. Neither primary paired contrast established an improvement. VMI reached 0.34602 on unseen stocks. No policy candidate met the minimum coverage constraint. There is no active historical trading series. The two post-run diagnostics use the saved logits and official session dates, separately from the frozen inference. The calibrated gate intervention changed 2,463 of 148,680 ETF decisions. The original event field stayed empty. The calendar adds eight eligible policy statement dates and ten eligible CPI dates to a separate descriptive breakdown. January 15 preceded the first eligible forecast. No model, threshold or test family was changed.

Reproduction and tooling changes after the freeze are confined to analysis, publication and recovery. The XGBoost adapter is recorded in section 17. The public release contains path-normalized executed notebook copies, per-epoch histories, all aggregate panel reports and the manuscript with four editable figures. The paper includes discussion and conclusions under the later full-study instruction. The prior placeholders are inactive. The official IEEE Access build, 40-reference audit and PDF review passed with class decoration diagnostics. Preserve the public reporting scripts and private originals separately.

**Next step.** Author review of names, affiliations, corresponding author, funding and disclosures before submission. Keep the current analysis fixed. Any model changes would need a separate protocol and fresh test data.
