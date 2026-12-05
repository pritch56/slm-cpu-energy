# fp32 vs bf16 note

Energy and CO2 per token are fitted separately for each numeric precision
and never pooled across precisions. The primary phase 3 fits use fp32 (the
precision policy in the phase 3 config). On CPUs without native bf16
arithmetic, bf16 weights are upcast or emulated, which can make bf16 slower
and more energy-hungry rather than cheaper, so a bf16 point is not
comparable with an fp32 point of the same model.

This dataset contains a single precision (fp32), so no bf16/fp32 ratio is available.
