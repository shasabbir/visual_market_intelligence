# Workstation verification, 29 December 2026

**Historical synthetic preflight.** The [later market study](../market_study/README.md) supersedes this status. The pilot preflight could not find the private project-root environment file. It stopped before a data request. No development freeze, historical test, 2025 data, performance estimates or trading backtest were produced in this preflight.

[Notebook runs](notebook-runs.json) lists the settings, paths, identities, wall times and status of each invocation. The local originals include executed notebooks with outputs and snapshots of the active package. The first smoke output was copied into its timestamped notebook directory before the revised smoke run.

| Check | Recorded outcome |
| --- | --- |
| Original and revised notebook smoke | 29.57 s and 8.99 s. Both passed at microbatch 32 on the RTX 4090. Peak CUDA tensor allocation was 217,764,352 bytes. |
| Real pilot | Failed in preflight after 6.73 s. No authorized data identity or training memory measurement exists. |
| Current synthetic engineering matrix | 26 jobs, 256 examples per partition, seed 17, two neural epochs, 96 finite updates, zero AMP skips. Matrix time 49.61 s. Peak per-model allocation 270,955,520 bytes. |
| Recovery | 15.39 s including fixture generation. Matching hashes for all 100 prediction files and 53 weights, with unchanged weight modification times. Reconciled manifest keys, labels, probabilities, metrics and any applicable simulated costs on both passes. |
| Cache | A separate 544-example Jupyter fixture exercised the multiprocess path. All minibatch tensors matched direct loading exactly, including both chart styles and HOG. |
| Regression suite | 83 passed in 16.34 s, 15 warnings on single-class test subsets. A scratch fixture exercised all 36 historical model/year checks, then rejected a changed MCC and missing predictions before provider access. |

[Engineering summary](engineering.json) records model sizes, training times, GPU allocations, split hashes, package identity and recovery. Memory is PyTorch peak allocated tensor memory, excluding driver overhead and other processes. The synthetic matrix uses independent random walks with seeds 100–103. Training, selection, calibration and policy subsets start in the first quarter of 2021, 2022, 2023 and 2024 respectively. The symbol names are placeholders. These engineering checks cannot estimate performance on market data. [View the generated inputs](synthetic_views.png).

## Repeat on the same software stack

See [installed versions](packages.txt) and [plan.md](../../plan.md) for setup. Use a fresh synthetic output directory to time the first pass. The local study uses the configured Jupyter kernel for each notebook stage. The separate command-line fixture calls the same pilot matrix with generated inputs.

```powershell
.venv\Scripts\python -m pytest -q
.venv\Scripts\python scripts/execute_local.py smoke
$f = "outputs/fixture_reproduction"
.venv\Scripts\python scripts/run_local_pilot.py --synthetic-engineering --samples 256 --epochs 2 --output $f
.venv\Scripts\python scripts/audit_local_pilot.py "$f/engineering" "$f/first.json"
.venv\Scripts\python scripts/verify_pilot_recovery.py "$f/engineering"
.venv\Scripts\python scripts/audit_local_pilot.py "$f/engineering" "$f/second.json" --baseline "$f/first.json"
```

Byte hashes identify the working files, including line endings. Use the recorded Windows checkout when resuming. The aggregate record excludes credentials, model weights, source data and per-observation outputs.
