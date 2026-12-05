# Phase 2 analysis (KAN-115, KAN-116)

Generated from the real sweep CSVs in `results/phase2/` with:

```
python experiments/analyze_phase2.py \
  results/phase2/results_output_length.csv \
  results/phase2/results_threads_batch.csv \
  results/phase2/results_precision_decoding.csv \
  --lengths results/phase2/results_lengths.csv \
  --fit results/phase2/results_9models.csv \
  --agreement results/phase2/results_estimators.csv results/phase2/results_models.csv \
  --out results/analysis_phase2
```

| Sweep (ticket) | CSV | Axes |
|---|---|---|
| Output length (KAN-109) | `results_output_length.csv` | `output_tokens` |
| Input length and task type (KAN-110) | `results_lengths.csv` | `input_length`, `task` |
| Threads and batch (KAN-111) | `results_threads_batch.csv` | `threads`, `batch` |
| Precision and decoding (KAN-112) | `results_precision_decoding.csv` | `dtype`, `decoding` |
| Nine-model fit (KAN-113) | `results_9models.csv` | size fit |
| Second estimator (KAN-113, KAN-114) | `results_estimators.csv`, `results_models.csv` | estimator agreement |

Each axis uses only the sweep that varies it. Paper macros and figures:
`python scripts/phase2_numbers.py`.
