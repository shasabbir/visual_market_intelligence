# VMI implementation and staged manuscript plan

Updated: 2026-10-11. Status: implementation and pre-results draft; no real-market results or profitability established.

## Objective and deliverables

Develop **Visual Market Intelligence: Price-Grounded Fusion for Intraday Market Prediction**, with a portable Kaggle experiment notebook and an IEEE Access-format LaTeX draft. The user runs research experiments in Kaggle and returns the executed notebook/evidence; the manuscript is completed in evidence-backed steps.

Primary artifacts: root `vmi_kaggle.ipynb`, this `plan.md`, and `paper/main.tex`. Supporting package `vmi/` contains data, models, optimization, metrics, and staged orchestration; `tests/` covers scientific logic; `scripts/` builds portable artifacts and integrates checked evidence. Supplied PDFs and `Good_paper_instructions/` are unchanged.

IEEE Access is the requested draft **format**, not a verified Q1 target selection or acceptance guarantee. Applied Soft Computing remains a possible venue, with fit/ranking/category/year still requiring confirmation. This is intraday research, not HFT/microstructure or live trading.

## Novelty rationale and falsifiers

The supplied 2025 IEEE Access base paper already combines numerical history, ViT charts, HOG and temporal processing (DOI 10.1109/ACCESS.2025.3589063). Its Table 3 BSE ablation reports historical-only accuracy 95.45% versus 92.71% for the full model, under that particular setting. These are author-reported figures, not reproduced results or universal evidence against fusion. Label-reporting ambiguities in that paper are not treated as proven leakage.

Fin-MNAS (10.1016/j.asoc.2025.113581) already searches chart/price/news fusion and suppresses redundancy. Chart-derived asset-pricing signals (10.1016/j.frl.2026.109585), chart prediction (10.1111/jofi.13268), and chart appearance sensitivity (10.1371/journal.pone.0253121) are established directions. Generic reconstruction/gating/consistency is not claimed new. Adjacent chart grounding such as ChartAnchor must be considered during competitor review, without falsely treating an unverified preprint as a Q1 base.

The narrower proposed contribution is **joint conditioning of shared-source forecasting fusion on historical OHLC reconstruction fidelity and rendering disagreement**. Charts are deterministic encodings of numerical inputs, not independent new information.

Reject or narrow the contribution if gains vanish against explicit numerical geometry, stronger numerical capacity, two-view conventional fusion, held-out styles, or untouched instruments. Accurate reconstruction without better forecasting does not support the central claim. Costs may erase economic gains even when predictive metrics improve; retain that outcome.

## Data and locked protocol

- Primary ETFs: SPY, QQQ, IWM, DIA, XLK, XLF, XLE, XLV, XLI, XLP.
- Transfer stocks: AAPL, MSFT, AMZN, JPM, XOM, JNJ, PG, KO, CAT, WMT. No fitting, selection, or threshold tuning on these stocks.
- Source: uploaded SIP CSV/Parquet plus provenance, or optional historical Alpaca SIP download via Kaggle Secrets. No silent IEX/provider/frequency substitution, paid access, or credentials in files.
- Required columns: symbol, timezone-aware bar-start timestamp, open, high, low, close, volume. Metadata includes provider, feed, timeframe=15Min, raw/split adjustment, extraction time, license/permission note, and timestamp convention.
- Validate annual/instrument presence, OHLC order, duplicate timestamps, regular-session grid, DST, and early closes. Off-grid intraday timestamps fail. Missing bars split contiguous dependency segments; no fabricated bars or shortened-time horizons.
- Historical inputs may span sessions; target trades may not cross overnight. Fixed instruments are not a survivorship-free market-wide universe. Historical revised and adjusted data are not a point-in-time live-feed reconstruction.
- Final-study training: 2018-2023. Model selection: January-April 2024. Calibration: May-August 2024. Policy selection: September-December 2024. Final in-domain/transfer evaluation: 2025.
- Historical folds test 2022/2023/2024 separately: train 2018 through Y-2; use Y-1 selection/calibration/policy subdivisions; test Y. These are separate commands/notebook fold runs, not automatically completed by the main development stage.
- Each sample uses 64 bars with finite-support indicators. EMA20/50 have 256-bar exponential support, explicitly distinct from an infinite recursive EMA. RSI14 uses rolling mean gains/losses; volatility uses 20 log changes. Recompute inside each partition. The first eligible issue bar has 319 observed bars of dependency support; exclude all incomplete windows/labels.
- Available after completed bar t; enter O(t+2), exit C(t+5). Label log(C(t+5)/O(t+2)): up >0.001, down <-0.001, flat otherwise. All five future-index bars and their prices must exist in the same session.

## Model and transforms

Sixteen numerical channels: OHLCV, EMA20/50, RSI, clock sine/cosine, historical volatility, session-gap flag, body, upper/lower wick, range. Every chart value is also provided numerically.

Use a known-window price bound over OHLC+EMA values, with 5% padding; normalize all rendered price coordinates with that bound. Volume is log1p, scaled by its known-window maximum; RSI/100; geometry divided by window price scale. Fit further feature standardization on training-window occurrences only. Rendering uses pre-standardization numerical values.

Two charts per sample: RGB 192x256, 4 horizontal pixels/candle, price/EMA panel128 rows, volume32, RSI32. Styles0/1 differ in nuisance colours/background/stroke. Styles2/3 are held out and remain distinct at paired inference, avoiding artificially zero rendering disagreement.

- Numerical encoder: linear16->128, learned64-position embeddings, two pre-LN Transformer blocks, four heads, FF256, GELU.
- Visual encoder: separately crop panels, shared 3x3 convolutions channels3->16->32->32, strides(2,2),(2,2),(2,1), padding1, GELU. Mean vertical pooling per panel; concatenate96 channels, project128, learned positions, one Transformer block.
- Numeric-query/visual-key/value attention, four heads, positions +/-1. Decoder receives **pre-cross-attention visual tokens only**: LayerNorm, MLP128->64->4, GELU/sigmoid.
- Two normalized OHLC reconstructions xhat0/xhat1 and known target x produce e=(L1(xhat0-x)+L1(xhat1-x))/8 and d=L1(xhat0-xhat1)/4 per candle.
- Detach e/d only on the gate-conditioning path. r=exp[-(e+d)/0.05]. g=r*sigmoid(MLP[N,Cbar,q,e,d]), with q=current historical volatility/session-gap; MLP260->64->1. F=N+g*(Cbar-N); mean-pool, LayerNorm, linear3-class logits.
- Loss: fused CE +0.2 numerical CE +0.2 mean visual CE +0.1 mean token cosine distance +0.1 mean Smooth-L1 OHLC loss (beta0.1). No unsupported confidence, causal interpretation, or theoretical guarantee.
- Both renderings and decoder remain active at full-model inference. Single-view ablation renders/encodes only once; its internal duplicate has zero disagreement. Gate-specific regime removal leaves the fair numerical feature set unchanged.

## Comparators, ablations, selection and statistics

Numerical: flattened-window XGBoost, two-layer LSTM, Transformer128, and a capacity-matched numerical Transformer (`numeric_wide`); explicit candle geometry included. The latter's width is chosen from multiples of four by parameter count only, within 2% of full VMI, never by validation or test performance. Report exact counts and widths. Derive training-majority predictions separately.

Visual/fusion: panel-CNN, small patch ViT from scratch, one-view concatenation, two-view concatenation, unrestricted cross-attention, equal-probability numerical-Transformer/chart-CNN ensemble, ViT-HOG-temporal IEEE adaptation. The adaptation does not claim exact TFT/pretrained reproduction or compare directly against published daily-task scores.

Ablations: no local alignment; no grounding loss; no error conditioning; no disagreement conditioning; no consistency loss; replace the learned sigmoid factor with 0.5 while retaining reliability; no gate regime inputs; single view; joint reliability conditioning removal; joint grounding/consistency loss removal; synchronous shuffled charts. Shuffling rotates images among instruments with identical availability time, preserving visual marginal and excluding future-image leakage; singleton groups remain unshuffled and must be counted.

Four neural tuning trials: LR {1e-4,3e-4} x dropout {.1,.2}; seed17 during selection. XGBoost: depth{3,6} x rate{.03,.1}, 300 trees, subsample/colsample .8. Ablations inherit selected full-model settings. Strongest numerical and conventional-fusion controls are fixed using validation macro-F1.

Optimization defaults: AdamW, weight decay1e-4, cosine schedule, effective batch128/microbatch32, max20epochs, patience3, best validation checkpoint, gradient clip1, CUDA AMP only. Final seeds17/42/2025. Preserve failures/exclusions and checkpoint RNG/optimizer/scaler/scheduler identities. Source/data/config changes invalidate incompatible continuation.

Primary metric: mean seed-wise macro-F1, with all three labels included. Supplementary: MCC, accuracy, classwise F1/precision/recall, confusion, NLL, Brier, 10-bin ECE, risk-coverage, grounding MAE/order violations/gates, transfer and held-out-style degradation.

Paired moving-day bootstrap: 2000 draws; joint day resampling across instruments and seeds; primary5-day blocks, sensitivity20. Report mean-seed macro-F1 differences, percentile95% intervals, centered two-sided bootstrap p-values, and Holm adjustment for two primary comparator tests. No pseudo-independent bar t-tests.

Causal high-volatility strata use train-manifest90th percentile. Official event CSV needs session,event,source_url (Federal Reserve/BLS); missing events remain pending, with no date guessing or 2025 tuning.

## Economic and efficiency evaluation

Long/cash, fixed equal capital slots, unlevered, no overnight positions. Issue anchors2,6,10,... imply nonoverlapping hourly entries4,8,12,...; missing eligible instrument slots stay cash. Require calibrated up probability >=threshold and greater than down/flat. Threshold grid .50-.75 step.05; validation-policy net return chooses among candidates with >=20% coverage. If none qualifies, abstain rather than relax the rule on test.

Costs1/5/10 basis points **per side**, five primary scenario; not measured costs. Trade return=(exit/entry)*(1-cost)/(1+cost)-1. Compound equal-instrument slot returns into daily returns. Report net return, daily Sharpe/Sortino with zero risk-free assumption, drawdown including starting equity1, eligible-anchor coverage, trades, and total capital turnover. No fills/liquidity/impact guarantees.

Record parameters, measured elapsed training time/peakGPU allocation, batch1 synchronized median/p95 latency with five warmups and30 measurements. Include transforms/rendering/transfer/full model; exclude source IO. Parameters are not physical energy or latency.

## Notebook, evidence and manuscript workflow

`smoke` default: synthetic fixtures only, isolated and never research table inputs. `pilot`: SPY/QQQ, at most256 samples/partition and2epochs for timing/gradient/checkpoint verification. Review pilot before the expensive full matrix. `development`: full eligible data with selection/calibration/policy and hashed freeze. `final`: refuse missing/tampered/source/data-mismatched freezes; evaluate fixed methods/seeds/ablations on2025. `export`: compact evidence ZIP.

Preserve full Kaggle outputs for continuation, including checkpoints and trusted scaler pickle. The compact return ZIP omits raw data and large checkpoints but contains manifests, predictions, decisions, settings, identities, runtime, failures, and metrics. Return the executed notebook plus this ZIP for writing. No claim is checked solely because a file exists.

Initial manuscript: real IEEE Access class/assets/fonts with provenance; substantive introduction/related work/gaps, one contribution list, implemented methods/equations, experimental design, preliminary closing sections, seven DOI-identified references, four editable vector figures. Unknown results/counts/hardware/authors/funding are marked pending; no sample identities/results are adopted. Expand to40-60 relevant mostly2023-26 references, full-method novelty review and notices checks before readiness. AI drafting/coding is acknowledged; final venue-compliant disclosure/citation requires author review.

Returned evidence is independently reconciled against raw predictions, manifest keys, configurations, and uncertainty before updating result tables/plots. Then revise discussion, limitations, conclusion, and finally abstract in steps. Keep negative findings and code-description version alignment.

## Verification and current outstanding work

Local scientific tests and notebook smoke are executed; exact final counts/build checks are recorded in `research/validation.md`. Tests cover labels/availability, DST/earlyclose, duplicates/OHLC, missing/offgrid bars, finite indicators/partitions, shared rendering, decoder isolation, gates/gradients, all baseline/ablation forward-backward paths, single-view render count, synchronous shuffling, costs/drawdown, calibration/selection/export, checkpoint mismatch, bootstrap pairing and freeze refusal.

Real-data access/license review, Kaggle GPU pilot/training, historical/final/transfer/robustness/economic results, official event calendar, final reference coverage, broader notices review, author facts, and Q1/venue verification remain outstanding. Local synthetic evidence does not satisfy any of these research result requirements.

No live trading, purchases, publication, submission, author contact, or automatic user-account upload is included.
