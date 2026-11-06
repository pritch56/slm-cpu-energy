# Energy and CO2 Cost of Small Language Models on CPUs

Code, raw results, figures and manuscript for a CPU energy/CO2 measurement of
six small open language models (CodeCarbon software energy tracking, fixed
seed 42, greedy decoding). The paper is `paper/main.pdf`.

## Contents

- `paper/` - LaTeX source, bibliography, generated number macros and the PDF.
- `experiments/` - measurement harness, analysis and configs (`config_v2.json`
  is the configuration behind the paper).
- `results/` - raw per-prompt CSVs (`results_v2.csv` is the main run),
  environment records, idle baseline, tables and figures
  (`results/analysis_v2/`).
- `scripts/paper_numbers.py` - regenerates every number quoted in the paper.

## Reproduce the tables, figures and paper numbers

Needs Python 3.12 and `matplotlib==3.10.8` (`pip install matplotlib==3.10.8`).
From the repository root:

```
python experiments/analyze_results.py results/results_v2.csv results/analysis_v2
python scripts/paper_numbers.py
```

The first command rebuilds the tables and figures in `results/analysis_v2/`
from the raw results; the second rebuilds `paper/generated/numbers.tex`.
Both are deterministic and leave the committed files unchanged.

Rebuild the PDF (needs latexmk and a TeX distribution): `make -C paper pdf`.

## Re-run the measurements

Re-measuring needs the pinned packages in `experiments/requirements.txt`
(`pip install -r experiments/requirements.txt`), downloads the models from the
Hugging Face Hub and takes a while. Energy is a CodeCarbon estimate on one
desktop CPU (AMD Ryzen 5 5500, Windows 11), so re-runs on other hardware will
give different absolute values; see the paper for the tolerance used.

```
python experiments/run_experiment.py --config experiments/config_v2.json
```

## Licence

Text, figures, code and data are released under CC BY 4.0
(`LICENSE`, https://creativecommons.org/licenses/by/4.0/). Models are
obtained from the Hugging Face Hub under their original licences.

## Citation

Pritchard, B. Energy and CO2 Cost of Small Language Models on CPUs. Repository: https://github.com/pritch56/slm-cpu-energy
