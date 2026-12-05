#!/usr/bin/env python3
"""Compare two results CSVs from run_experiment.py for reproducibility.

Checks (exit 1 on any failure):
  * same (model, prompt_index) rows in both runs;
  * generated output length identical (greedy decoding is deterministic);
  * per-model total energy_kwh within --tolerance (relative, default 0.10).

Tolerance rationale: wall-clock power draw on a shared desktop CPU varies
with background load, boost clocks and CodeCarbon's TDP-based estimate, so
exact energy equality is not expected. Per-model totals average out
per-prompt jitter; 10% is wide enough for that noise yet far tighter than
the ~10x gaps between models. Cold-start runs (first model download or
disk-cache load) fall outside it and must not be used as the baseline.
"""
import argparse
import csv
import sys

DEFAULT_TOLERANCE = 0.10


def load(path):
    with open(path, newline="", encoding="utf-8") as f:
        return {(r["model"], r["prompt_index"], r.get("repeat", "")): r
                for r in csv.DictReader(f)}


def model_totals(rows):
    totals = {}
    for (model, *_), r in rows.items():
        totals[model] = totals.get(model, 0.0) + float(r["energy_kwh"])
    return totals


def compare(base, rerun, tolerance=DEFAULT_TOLERANCE):
    """Return a list of human-readable problems (empty means match)."""
    problems = []
    if base.keys() != rerun.keys():
        problems.append("row sets differ: "
                        f"{sorted(base.keys() ^ rerun.keys())}")
        return problems
    for key in sorted(base):
        if base[key]["output_chars"] != rerun[key]["output_chars"]:
            problems.append(f"output differs for {key}")
    tb, tr = model_totals(base), model_totals(rerun)
    for model in sorted(tb):
        rel = abs(tr[model] - tb[model]) / tb[model] if tb[model] else (
            0.0 if tr[model] == 0 else float("inf"))
        if rel > tolerance:
            problems.append(
                f"{model}: energy differs {rel:.1%} (> {tolerance:.0%})")
    return problems


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base")
    p.add_argument("rerun")
    p.add_argument("--tolerance", type=float, default=DEFAULT_TOLERANCE)
    p.add_argument("--subset", action="store_true",
                   help="compare only the models present in the rerun "
                        "(for reruns of a few models from a larger sweep)")
    a = p.parse_args(argv)
    base, rerun = load(a.base), load(a.rerun)
    if a.subset:
        models = {key[0] for key in rerun}
        base = {k: r for k, r in base.items() if k[0] in models}
    problems = compare(base, rerun, a.tolerance)
    tb, tr = model_totals(base), model_totals(rerun)
    for model in sorted(tb):
        print(f"{model}: base={tb[model]:.3e} kWh "
              f"rerun={tr.get(model, float('nan')):.3e} kWh")
    if problems:
        print("MISMATCH:\n  " + "\n  ".join(problems))
        return 1
    print(f"OK: rerun within {a.tolerance:.0%} tolerance")
    return 0


if __name__ == "__main__":
    sys.exit(main())
