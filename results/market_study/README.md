# VMI workstation study

The locked analysis completed at 23:01:07 UTC on 31 December 2026 (05:01 on 1 January 2027 local time). The notebook used the vmi-gpu Jupyter kernel, Python 3.12.16, PyTorch 2.11.0+cu128 and one 24 GiB RTX 4090. The authorized data were split-adjusted historical Alpaca SIP 15-minute bars. No live order was placed.

## Results

The original development freeze and all 36 historical panels passed verification before the 2025 request. Each final panel contains 49,560 forecasts over 238 sessions. We compared three fits per neural configuration. Validation fixed the LSTM and one-view concatenation as the two primary comparators. Scores below are pooled within seed and averaged over seeds. Intervals and Holm-adjusted p-values use 2,000 five-session paired block samples.

| Model | 2025 ETF macro-F1 | VMI minus comparator | 95% interval | Adjusted p | Unseen stocks |
| --- | ---: | ---: | ---: | ---: | ---: |
| VMI | 0.39669 | | | | 0.34602 |
| LSTM | 0.39238 | +0.00431 | [−0.00335, 0.01161] | 0.517 | 0.34565 |
| One-view concatenation | 0.39623 | +0.00046 | [−0.00508, 0.00659] | 0.888 | 0.34629 |
| XGBoost, descriptive | 0.39980 | | | | 0.36192 |

Both paired intervals include zero, also with 20-session blocks. VMI changed 0.68% of ETF classes under alternate styles. The full model and rotated-chart control achieved similar macro-F1. A separate exploratory intervention used saved numerical-only logits from the same classifier, retaining its calibration temperature. Enabling the visual mixture corrected 818 decisions and harmed 910 across seeds. Another 735 changed between two wrong classes. This intervention cannot remove the effects of joint training.

All 78 eligible policy selections abstained under the 20% minimum coverage rule. The three majority baselines have no policy. The historical backtest would apply 1, 5 or 10 basis points per side to active trades. No trade qualified. The header-only backtests.csv and missing thresholds in decisions.csv reflect this outcome. No active performance series or profitability estimate exists.

## Evidence map

| Files | Contents |
| --- | --- |
| [execution.json](execution.json), [settings.json](settings.json), [verification.json](verification.json) | Source, notebook, adapter, original run records, cache checksums, kernel, GPU, environment, portable development configuration and final identities. Last provenance refresh on restart is distinct from original retrieval on December 29–30 UTC. |
| [notebooks](notebooks) | Copies of the 12 real-data notebook executions from the first successful pilot onward, including interrupted attempts. Local path prefixes are replaced by a dot. Hashes in execution.json refer to the original local files. The main runnable notebook remains at the repository root. |
| [pilot.json](pilot.json), [development_inputs.json](development_inputs.json), [heldout_inputs.json](heldout_inputs.json), [sample_counts.json](sample_counts.json) | Replay checks, eligibility, coverage and outcome verification. |
| [model_selection.json](model_selection.json), [development_gate.json](development_gate.json), [historical.csv](historical.csv) | Pre-test decisions, raw selection-period intervention and 2022–2024 tests. |
| [model_metrics.csv](model_metrics.csv), [reports.jsonl](reports.jsonl) | 162 standard and 132 alternate-style evaluations. Full aggregate reports include all 36 historical evaluations, confusion matrices, class scores, risk and volatility strata. Test denotes ETFs and transfer denotes unseen stocks. |
| [comparisons.json](comparisons.json), [by_symbol.csv](by_symbol.csv) | Paired ETF inference and descriptive per-instrument breakdowns. |
| [diagnostics.csv](diagnostics.csv), [style.csv](style.csv), [exploratory_gate.csv](exploratory_gate.csv) | Reconstruction, agreement, class changes, probability shifts and calibrated same-head intervention. Deltas use enabled minus disabled. |
| [calendar.csv](calendar.csv), [event_scores.csv](event_scores.csv) | Separate post-run session breakdown. No event input was used during model fitting or in the original reports. |
| [decisions.csv](decisions.csv), [backtests.csv](backtests.csv) | Temperatures, threshold decisions and active backtest rows, if any. |
| [epochs.csv](epochs.csv), [resources.csv](resources.csv), [xgb_equivalence.json](xgb_equivalence.json) | Epoch histories, fit costs, inference latency and independent adapter equivalence check. |

We checked eight regular statement dates against the [Federal Reserve calendar](https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm) and 11 publication dates against the [BLS release archive](https://www.bls.gov/bls/news-release/cpi.htm). The calendar links to each individual release. October 2025 CPI was unpublished. January 15 preceded the first eligible forecast on January 22. The 18 included sessions and 220 other sessions partition the test year. Session membership says nothing about whether an individual forecast preceded the announcement. These post-run groups are descriptive. The original event field in reports.jsonl records the empty calendar configuration at execution time.

## Runtime, recovery and verification

The 233 neural fits comprise 41 development fits, 40 in each of three historical folds and 72 final fits. Completed epoch time was 54.57 hours, including validation, of which 25.18 hours were in the final stage. This excludes partial epochs, outages, data preparation, tree fits, prediction and reporting. Elapsed wall time from the first real development start to reconciliation was 58 hours 55 minutes including interruptions. Peak allocated PyTorch tensor memory was 270,955,520 bytes (258.4 MiB). The 1,819 epochs recorded 3,655,201 finite updates and 289 mixed-precision overflow skips.

Two development kernel failures, a restart during 2023, a native scaling failure on the 2023 replay, and a user pause followed by reboot during the final stage required recovery. The failed and interrupted notebooks remain available. Elapsed times are null where the kernel did not write an end record. The 2023 replay and subsequent stages used the separately hashed batch scaling adapter. Replaying 2022 reproduced every scaled feature and every tree probability exactly. The final restart resumed VMI seed 42 after epoch 2. The final private snapshot verified 2,879 unique objects across 3,575 files. See [plan sections 14–21](../../plan.md).

## Reproduction

The original workstation keeps outputs/notebooks, outputs/workstation_study and outputs/recovery private, including price-bearing predictions, checkpoints, cache and full snapshot history. Licensed data and account credentials are excluded. The public aggregates support reproducing the manuscript tables and paired figure without a data subscription. Run the following at the repository root with pandas installed.

```powershell
python scripts/paper_tables.py
```

See the [paper build guide](../../paper/README.md) to recompile the figure and manuscript. On the original workstation, the following commands recompute the analysis and refresh the public aggregates from the complete local records without training. Review local paths and credentials before distributing any new notebook export.

```powershell
.venv/Scripts/python.exe scripts/reconcile_study.py
.venv/Scripts/python.exe scripts/report_study.py
.venv/Scripts/python.exe scripts/export_study.py
.venv/Scripts/python.exe scripts/paper_tables.py
```

The source and cache hashes allow an authorized researcher to compare versions. The original freeze also binds local paths. A fresh replication should use its own run directory and freeze. Keep this test year out of future development decisions.
