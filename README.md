# How Energy and CO2 per Token Scale with Model Size for Small Language Models on a CPU

Code, raw results, figures and manuscript for a measurement of how the CPU
energy use and estimated CO2 emissions per generated token scale with model
size, across 24 small open language models from 7 families (CodeCarbon
software energy tracking, fixed seed 42, greedy decoding, fp32). The paper is
`paper/main.pdf`.

## Contents

- `paper/` - LaTeX source, bibliography, generated number macros, tables,
  figures (`paper/generated/`) and the PDF.
- `experiments/` - measurement harness, analysis and configs.
  `config_phase3.json` is the 24-model scaling sweep behind the main results;
  `config_v2.json` is the six-model pilot (appendix) and
  `config_phase2_*.json` are the inference-settings sweeps (appendix).
- `results/` - raw per-prompt CSVs and environment records:
  `results/phase3/results_phase3.csv` is the main scaling run (14,400
  generations), `results/results_v2.csv` the pilot and `results/phase2/` the
  settings sweeps, with analysis tables and figures alongside.
- `scripts/` - regenerate every number quoted in the paper
  (`phase3_numbers.py`, `paper_numbers.py`, `phase2_numbers.py`).

## Reproduce the tables, figures and paper numbers

Needs Python 3.12 and `matplotlib==3.10.8` (`pip install matplotlib==3.10.8`).
From the repository root:

```
python experiments/analyze_results.py --scaling
python scripts/phase3_numbers.py
python experiments/analyze_results.py results/results_v2.csv results/analysis_v2
python scripts/paper_numbers.py
python scripts/phase2_numbers.py
```

The first two rebuild the scaling tables, figures and macros in
`paper/generated/` from the 24-model run; the next two do the same for the
pilot (`results/analysis_v2/`); the last regenerates the settings-sweep
macros from `results/analysis_phase2/`. All are deterministic and leave the
committed files unchanged.

Rebuild the PDF (needs latexmk and a TeX distribution): `make -C paper pdf`.

## Re-run the measurements

Re-measuring needs the pinned packages in `experiments/requirements.txt`
(`pip install -r experiments/requirements.txt`), downloads the models from the
Hugging Face Hub and takes a while (the scaling sweep took about 21 hours of
generation time). Energy is a CodeCarbon estimate on one desktop CPU (AMD
Ryzen 5 5500, Windows 11), so re-runs on other hardware will give different
absolute values; see the paper for the tolerance used.

```
python experiments/run_experiment.py --config experiments/config_phase3.json
python experiments/run_experiment.py --config experiments/config_v2.json
```

## Licence

Text, figures, code and data are released under CC BY 4.0
(`LICENSE`, https://creativecommons.org/licenses/by/4.0/). Models are
obtained from the Hugging Face Hub under their original licences.

## Citation

Pritchard, B. How Energy and CO2 per Token Scale with Model Size for Small Language Models on a CPU. Repository: https://github.com/pritch56/slm-cpu-energy
