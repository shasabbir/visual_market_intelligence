# Visual Market Intelligence (VMI)

VMI combines a numerical model with two charts of the same prices. A decoder reconstructs historical OHLC from each image. Its error and cross-style disagreement limit each candle's visual contribution.

**Completed study, 1 January 2027.** [IEEE Access manuscript](paper/vmi_draft.pdf) | [Aggregate results and executed notebooks](results/market_study/README.md) | [Research log](plan.md) | [Source ledger](research/reference-ledger.csv)

After three historical folds and a development freeze, VMI scored 0.3967 macro-F1 on the 2025 ETFs, compared with 0.3924 for the LSTM and 0.3962 for one-view concatenation. Both paired 95% intervals include zero. The frozen policy abstained. No active trading results are available. The 2025 results have now been examined. Further model selection needs an independent evaluation period.

## Start in JupyterLab on Windows

1. Copy the working project and set up the CUDA-enabled **VMI GPU (Python 3.12)** kernel. Follow [plan.md](plan.md) for the environment and exact settings.
2. Open `vmi_local.ipynb` and run all cells with `STAGE = "smoke"`. Confirm that the synthetic CUDA/AMP check passes on the RTX 4090.
3. For real data, set `DATA_SOURCE = "alpaca"` with a private `.env` containing `ALPACA_API_KEY` and `ALPACA_SECRET_KEY`. Set the actual `ALPACA_LICENSE_NOTE`. Alternatively use `DATA_SOURCE = "upload"` with local SIP bars and their provenance JSON.
4. Run `pilot`; inspect coverage, GPU memory, elapsed time, finite gradients and checkpoint recovery. Then run `development`, followed by `development` with `HISTORICAL_FOLD` set to `2022`, `2023` and `2024` in separate runs. Use `final` with `HISTORICAL_FOLD = None` when the frozen development and fold outputs are ready.
5. Keep the same `RUN_DIR`, configuration, data identity and environment during continuation. Rerun the same stage to resume compatible checkpoints. The compact ZIP is for evidence review. Preserve the full run folder for continuation.

The active workflow runs entirely on the workstation. `vmi_kaggle.ipynb` and the example JSON configurations retain the historical workflow and support its regression checks.

## Uploaded data contract

CSV/Parquet columns: `symbol,timestamp,open,high,low,close,volume`. A timestamp must include UTC offset, represent the bar **start**, and lie on the NYSE RTH 15-minute grid. Prices must satisfy OHLC ordering. No missing-bar imputation is performed.

Provenance JSON example (replace descriptive values with actual facts):

```json
{
  "provider": "Alpaca",
  "feed": "sip",
  "timeframe": "15Min",
  "adjustment": "split",
  "timestamp_convention": "bar_start_utc",
  "extracted_at": "ACTUAL_UTC_EXTRACTION_TIME",
  "license": "ACTUAL_PERMISSION_AND_RESTRICTIONS"
}
```

Primary ETFs require 2018-2025 data; transfer stocks require 2025. Pilot needs SPY/QQQ across the development periods. Annual presence is checked, but the coverage report must also be reviewed for gaps and anomalies. The code does not interpret a license note as proof that permission exists.

Optional official event calendar CSV: `session,event,source_url`, with ISO date, `FOMC`/`CPI`, and a Federal Reserve/BLS URL. The frozen run left it empty. The dated calendar and a separate descriptive analysis are in results/market_study.

## Local development

### Local diagnostics

The local engineering pilot exercises every configured baseline and ablation (26 jobs by default, including two reliability-scale controls and the probability ensemble), calibration, threshold routing, prediction reconciliation, and held-out styles. Its synthetic route uses four distinct fixture years and never 2025. Nothing from that route may enter research performance tables.

```text
python scripts/run_local_pilot.py --synthetic-engineering --samples 128 --epochs 2 --output outputs/YOUR_NEW_ENGINEERING_RUN
python scripts/verify_pilot_recovery.py outputs/YOUR_NEW_ENGINEERING_RUN/engineering
```

To run the actual local market pilot, supply authorized SPY/QQQ SIP bars covering 2018–2024 and truthful provenance:

```text
python scripts/run_local_pilot.py --data-path PATH_TO_BARS --metadata-path PATH_TO_METADATA --output outputs/YOUR_NEW_MARKET_PILOT
```

Or use the private local `.env` route (the file is ignored by Git and its values are never printed or copied):

```powershell
python scripts/run_local_pilot.py --alpaca-env .env --license-note "Private research access through my Alpaca account; redistribution is not authorized." --samples 256 --epochs 2 --output outputs/YOUR_NEW_MARKET_PILOT
```

Use `vmi_local.ipynb` for the GPU pilot and full study. The earlier capped CPU pilot established that the code paths execute with SPY/QQQ. See the aggregate results for the completed workstation run.

Checkpoint identities now include scientific settings, split content, scaler state, numeric feature hashes and rendered-view settings. Interrupted writes preserve prior committed checkpoints. Changed semantic configurations require a new run directory; do not patch old specifications or freezes. The optional bounded uint8 image cache changes storage only. Pilot sampling retains synchronous cross-asset pairs for the shuffled control.

The `no_grounding_loss` ablation is explicitly an **untrained-decoder negative control**. The new `no_grounding_mechanism` control removes the grounding objective and both reconstruction-derived gate descriptors together. Neither is presented as proof of mechanism value without real-data comparisons.

Python 3.10+:

```text
python -m venv .venv
python -m pip install -r requirements.txt
python -m pytest -q
python -m vmi --stage smoke
python scripts/build_local_notebook.py
```

Use the environment's Python executable after activation. Real-data CLI runs accept `--config PATH_TO_JSON`; all fields are the `Config` dataclass fields. `--fold YEAR` runs one historical development fold. No API keys belong in configuration JSON.

## Draft and evidence

[Build the IEEE Access draft](paper/README.md) from `paper/main.tex` with pdfLaTeX and BibTeX. The active figures are editable TikZ files under `paper/figures`. The official class and assets are recorded in `paper/template-provenance.json`.

`research/` records sources, unresolved reference checks, requirements, and claim status. Results are populated only from recorded runs. The guide's 40-60-reference target is a final-paper requirement, not permission to pad the initial draft.

## Known scientific boundaries

- This is intraday prediction, not HFT, order-book modelling, or executable trading.
- Charts are deterministic representations of already available numerical data.
- The IEEE comparator is a ViT-HOG-TFT-inspired **adaptation**, not an exact reproduction: it implements feature selection, LSTM recurrence, self-attention, gated residual processing, patch-ViT and HOG fusion, while unavailable pretrained resources and original settings are not guessed.
- The capacity control `numeric_wide` chooses a four-head-compatible width by parameter count only, within 2% of VMI. Report exact counts; it is not an exact architectural match.
- Historical revised bars and split adjustments are not a point-in-time feed reconstruction.
- The fixed surviving instruments limit generalization and do not establish market-wide economic value.
- OHLC reconstruction and gate magnitudes are diagnostics, not explanations or calibrated market confidence.
- No data purchase, live order, publication, submission, or author contact is included.
