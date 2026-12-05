# Phase 2: three added models (KAN-113)

- `results_models.csv` - SmolLM2-360M, Qwen2.5-0.5B and pythia-410m on the v2
  prompt set (30 prompts x 5 repeats = 450 rows), seed 42, 32 new tokens,
  greedy. Config: `experiments/config_phase2_models.json`.
- `environment_models.json` - `record_env.py` output; `run_models.log` - run log.
  Run time about 40 minutes (cap: 1 hour). Machine idle (~5% CPU) at start.
- `results_9models.csv` - `results/results_v2.csv` plus the new rows (9 models);
  `analysis_9models/` - tables, figures and the size-vs-energy fit from it
  (`python scripts/fit_nine_models.py`). Fit: slope 0.373, R2 0.857, n = 9
  (v2 alone: slope 0.312, R2 0.875, n = 6).
- Parameter counts added to `MODEL_PARAMS` in `experiments/analyze_results.py`.

Note: a stale 0-byte CodeCarbon lock (`%TEMP%/.codecarbon.lock`, no live
process) made the first attempt exit without measuring; it was discarded and
the run restarted after the lock was removed.
