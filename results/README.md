# Results and reproducibility (KAN-45)

- `results.csv` - full run (3 models x 5 prompts, seed 42, CPU only).
- `results_rerun.csv` - independent rerun, same config and seed.
- `cold_start_run.csv` - first-ever run (cold disk/model cache); kept for
  transparency, not used as baseline.
- `environment.json` - hardware, OS, Python and package versions
  (AMD Ryzen 5 5500, 5C/10T, 32 GB RAM, Windows 11, Python 3.12.10,
  codecarbon 2.8.4, transformers 4.52.4, torch 2.7.1).

Regenerate: `python experiments/run_experiment.py --config experiments/config_full.json`
(rerun config: `config_rerun.json`), then
`python experiments/compare_runs.py results/results.csv results/results_rerun.csv`.

## Tolerance

Generated output length must match exactly (greedy decoding). Per-model total
energy (kWh) must agree within **10%** relative. Rationale: CPU power on a
desktop varies with background load and boost clocks, so exact equality is
not expected; per-model totals average out per-prompt jitter, and 10% is far
tighter than the ~10x gaps between models. Observed differences: pythia-70m
+0.8%, distilgpt2 -0.8%, tiny-gpt2 -0.4%.

## Caveat

The cold-start run's distilgpt2 total was ~3x higher (first prompt 7.6 s:
model download/disk-cache load). Always warm the cache before the baseline.
Energy is CodeCarbon's estimate (CPU TDP-based on this machine), not a
wall-power measurement.

## Second energy estimator (KAN-71)

`run_experiment.py` logs `cpu_time_s` and `energy_cputdp_kwh` next to the
CodeCarbon `energy_kwh`. The second estimator is process CPU time (psutil,
user+system) x per-core TDP (`cpu_tdp_w` in the config, default 65 W, divided
by physical cores). `results/results_estimators.csv` is one run of
`experiments/config_estimators.json`; `python experiments/compare_estimators.py`
writes `results/analysis/estimator_comparison.{csv,md}`.

## Idle baseline and net energy (KAN-72)

`idle_baseline.csv` - idle machine measured with CodeCarbon for as long as the
experiment (`python experiments/measure_idle.py --match results/results.csv`;
close other apps first). `analyze_results.py` subtracts idle power x duration
from each row and adds `total_net_energy_kwh` / `mean_net_energy_kwh` to the
tables. Net values are not floored, so they can be slightly negative.

Finding: idle power (54.4 W) equals CodeCarbon's average power during
inference, so net energy is ~0 (about -0.5% of gross). CodeCarbon's
TDP-based CPU estimate is near-constant and cannot separate idle from active
load; use the CPU-time estimator (`estimator_comparison.md`) for load-sensitive
numbers.

## v2 analysis used by the manuscript (KAN-88)

`analysis_v2/` holds the tables and figures for the manuscript, regenerated
from `results_v2.csv` (6 models x 30 prompts x 5 repeats) with
`python experiments/analyze_results.py results/results_v2.csv results/analysis_v2`.
`scripts/paper_numbers.py` reads `results_v2.csv`, `results_v2_rerun.csv`,
`idle_baseline.csv` and `analysis/estimator_comparison.csv` (the second
estimator was only logged in the earlier 3-model run). `scripts/audit_numbers.py`
checks that `analysis_v2/` and `paper/generated/numbers.tex` regenerate.

Recheck caveat: tiny-gpt2 differs by 41.1% between `results_v2.csv` and
`results_v2_rerun.csv` (> 10% tolerance) because three first-repeat runs in the
baseline were slow; the other five models are within 7.6%.
