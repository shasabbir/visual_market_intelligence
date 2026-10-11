# Visual Market Intelligence (VMI)

Pre-results research implementation: price-grounded, rendering-conditioned fusion for US intraday prediction. No profitability or publication-quality empirical result is established yet.

## Start on Kaggle

1. Upload `vmi_kaggle.ipynb`. It embeds the tested Python package; no repository upload is required.
2. Run its default `STAGE = "smoke"`. This uses synthetic fixtures only.
3. Attach your SIP 15-minute CSV/Parquet and metadata, or choose `DATA_SOURCE = "alpaca"` and add Kaggle Secrets `ALPACA_API_KEY` / `ALPACA_SECRET_KEY`. Describe your permitted use in `ALPACA_LICENSE_NOTE`.
4. Set `STAGE = "pilot"`; use a GPU. Return the executed notebook and exported `vmi_evidence.zip` so runtime, data coverage, and training behaviour can be checked before expensive comparisons.
5. After pilot review, run `development`. The full matrix includes four tuning trials per neural baseline. This can require multiple Kaggle sessions; completed compatible checkpoints resume automatically.
6. Historical folds use `HISTORICAL_FOLD = 2022`, `2023`, or `2024` with the same data. Each uses training through two years before its test, then separate selection/calibration/policy blocks in the preceding year. These runs are not implied by running `development`.
7. Save the notebook version to preserve `/kaggle/working/vmi_outputs`. Attach the prior output directory to a fresh run and set `RESUME_DIR` if needed. Do not resume into a nonempty destination.
8. For `final`, set `FREEZE_PATH` to the restored `development/frozen.json`. Final choices, source/data identities, model list, seeds, and ablations are taken from this record. Source changes require development to be rerun; do not patch the freeze to bypass it.

The compact evidence ZIP omits checkpoints, scaler pickles, and raw data. Keep **the full Kaggle output directory** for continuation; return the compact ZIP and executed notebook for manuscript integration. Do not upload licensed raw data publicly. Load only your own trusted checkpoints/pickles.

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

Optional official event calendar CSV: `session,event,source_url`, with ISO date, `FOMC`/`CPI`, and a Federal Reserve/BLS URL. Without it, event-stratified evaluation is explicitly pending. Do not populate event dates from memory.

## Local development

Python 3.10+:

```text
python -m venv .venv
python -m pip install -r requirements.txt
python -m pytest -q
python -m vmi --stage smoke
python scripts/build_notebook.py
```

Use the environment's Python executable after activation. Real-data CLI runs accept `--config PATH_TO_JSON`; all fields are the `Config` dataclass fields. `--fold YEAR` runs one historical development fold. No API keys belong in configuration JSON.

## Draft and evidence

`paper/main.tex` is an IEEE Access-format draft, not a submission-ready paper. Build from `paper` with `latexmk -pdf -interaction=nonstopmode -outdir=build main.tex`. Generate figures with `python scripts/build_figures.py`. The official class/assets are recorded in `paper/template-provenance.json`.

`research/` records sources, unresolved reference checks, requirements, and claim status. Results are populated only from recorded runs. The guide's 40-60-reference target is a final-paper requirement, not permission to pad the initial draft.

## Known scientific boundaries

- This is intraday prediction, not HFT, order-book modelling, or executable trading.
- Charts are deterministic representations of already available numerical data.
- The IEEE comparator is a ViT-HOG-temporal **adaptation**, not an exact TFT reproduction: pretrained resources and missing original settings are not guessed.
- The capacity control `numeric_wide` chooses a four-head-compatible width by parameter count only, within 2% of VMI. Report exact counts; it is not an exact architectural match.
- Historical revised bars and split adjustments are not a point-in-time feed reconstruction.
- The fixed surviving instruments limit generalization and do not establish market-wide economic value.
- OHLC reconstruction and gate magnitudes are diagnostics, not explanations or calibrated market confidence.
- No data purchase, live order, publication, submission, or author contact is included.
