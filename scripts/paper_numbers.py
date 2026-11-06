"""Generate paper/generated/numbers.tex from experiment outputs (KAN-88).

Every number quoted in the manuscript is a macro defined here, computed from
the v2 results (results_v2.csv and its recheck run),
experiments/config_v2.json, the idle baseline and the separate
estimator-comparison run, so no figure in the prose or tables is hand-typed.

Usage: python scripts/paper_numbers.py
"""
import csv
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

import analyze_results  # noqa: E402
from compare_runs import DEFAULT_TOLERANCE  # noqa: E402

RESULTS = ROOT / "results" / "results_v2.csv"
RERUN = ROOT / "results" / "results_v2_rerun.csv"
CONFIG = ROOT / "experiments" / "config_v2.json"
ENV = ROOT / "results" / "environment.json"
IDLE = ROOT / "results" / "idle_baseline.csv"
ESTIMATORS = ROOT / "results" / "analysis" / "estimator_comparison.csv"
OUT = ROOT / "paper" / "generated" / "numbers.tex"

KWH_TO_MWH = 1e6   # 1 kWh = 1e6 mWh
KG_TO_MG = 1e6     # 1 kg = 1e6 mg
# Macro-name stems for the models in config_v2.json.
STEMS = {
    "sshleifer/tiny-gpt2": "TinyGPT",
    "distilgpt2": "DistilGPT",
    "gpt2": "GPTTwo",
    "EleutherAI/pythia-70m": "Pythia",
    "EleutherAI/pythia-160m": "PythiaLarge",
    "HuggingFaceTB/SmolLM2-135M": "SmolLM",
}
TEX_SPECIAL = {"&": "\\&", "%": "\\%", "_": "\\_", "#": "\\#", "$": "\\$"}


def read_rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def per_model(rows):
    out = {}
    for r in rows:
        m = out.setdefault(r["model"], {"e": [], "d": [], "c": []})
        m["e"].append(float(r["energy_kwh"]))
        m["d"].append(float(r["duration_s"]))
        m["c"].append(float(r["emissions_kg"]))
    return out


def n_repeats(rows):
    """Number of repeats per (model, prompt); must be the same everywhere."""
    counts = {}
    for r in rows:
        key = (r["model"], r["prompt_index"])
        counts[key] = counts.get(key, 0) + 1
    if len(set(counts.values())) != 1:
        raise ValueError("unequal repeat counts across (model, prompt)")
    return next(iter(counts.values()))


def compute(results=RESULTS, rerun=RERUN, config=CONFIG, env=ENV,
            idle=IDLE, estimators=ESTIMATORS):
    """Return an ordered {macro_name: formatted_value} mapping."""
    cfg = json.loads(Path(config).read_text(encoding="utf-8"))
    environment = json.loads(Path(env).read_text(encoding="utf-8"))
    rows = read_rows(results)
    base = per_model(rows)
    again = per_model(read_rows(rerun))
    reps = n_repeats(rows)
    stats = {s["model"]: s for s in analyze_results.model_stats(
        analyze_results.load(results))}
    vals = {
        "NSeed": str(cfg["seed"]),
        "NTokens": str(cfg["max_new_tokens"]),
        "NPrompts": str(len(cfg["prompts"])),
        "NModels": str(len(cfg["models"])),
        "NRepeats": str(reps),
        "NRuns": str(len(cfg["prompts"]) * reps),
        "NLogicalCPUs": str(environment["logical_cpus"]),
        "CPUModel": environment["cpu_model"],
        "CodeCarbonVersion": environment["packages"]["codecarbon"],
        "TransformersVersion": environment["packages"]["transformers"],
        "TorchVersion": environment["packages"]["torch"],
        "PythonVersion": environment["python"],
        "OSRelease": environment["os"].split("-")[1],
        "TolerancePct": f"{DEFAULT_TOLERANCE * 100:.0f}",
        "BootstrapResamples": str(analyze_results.BOOTSTRAP_RESAMPLES),
        "CILevel": f"{analyze_results.CI_LEVEL * 100:.0f}",
    }
    totals, diffs = {}, {}
    for model in cfg["models"]:
        s, d, st = STEMS[model], base[model], stats[model]
        # Energy for one pass over the prompt set: the sum over all runs
        # divided by the number of repeats.
        totals[model] = sum(d["e"]) / reps
        vals[s + "Total"] = f"{totals[model] * KWH_TO_MWH:.2f}"
        vals[s + "Mean"] = f"{st['mean_energy_kwh'] * KWH_TO_MWH:.3f}"
        vals[s + "CILow"] = f"{st['ci95_low_kwh'] * KWH_TO_MWH:.3f}"
        vals[s + "CIHigh"] = f"{st['ci95_high_kwh'] * KWH_TO_MWH:.3f}"
        vals[s + "Std"] = f"{statistics.stdev(d['e']) * KWH_TO_MWH:.3f}"
        vals[s + "Dur"] = f"{statistics.fmean(d['d']):.2f}"
        vals[s + "CO"] = f"{sum(d['c']) / reps * KG_TO_MG:.2f}"
        vals[s + "PerTok"] = f"{st['mean_energy_per_token_j']:.2f}"
        vals[s + "PerTokLow"] = f"{st['ci95_low_per_token_j']:.2f}"
        vals[s + "PerTokHigh"] = f"{st['ci95_high_per_token_j']:.2f}"
        vals[s + "ParamsM"] = f"{st['params'] / 1e6:.1f}"
        diffs[model] = (abs(sum(again[model]["e"]) - sum(d["e"]))
                        / sum(d["e"]) * 100)
        vals[s + "RerunDiff"] = f"{diffs[model]:.1f}"
    lo = min(totals, key=totals.get)
    hi = max(totals, key=totals.get)
    vals["LowModel"] = lo.split("/")[-1]
    vals["HighModel"] = hi.split("/")[-1]
    vals["LowTotal"] = f"{totals[lo] * KWH_TO_MWH:.2f}"
    vals["HighTotal"] = f"{totals[hi] * KWH_TO_MWH:.2f}"
    vals["SpreadRatio"] = f"{totals[hi] / totals[lo]:.1f}"
    worst = max(diffs, key=diffs.get)
    others = [v for m, v in diffs.items() if m != worst]
    vals["WorstRerunModel"] = worst.split("/")[-1]
    vals["MaxRerunDiff"] = f"{diffs[worst]:.1f}"
    vals["MaxRerunDiffOthers"] = f"{max(others):.1f}"
    fit = analyze_results.fit_from_stats(list(stats.values()))
    vals["FitSlope"] = f"{fit['slope']:.2f}"
    vals["FitRSquared"] = f"{fit['r2']:.2f}"
    vals["FitN"] = str(fit["n"])
    # Net energy: subtract idle power x duration from every run.
    idle_w = analyze_results.load_idle_power_w(idle)
    net_rows = analyze_results.add_net_energy(analyze_results.load(results),
                                              idle_w)
    gross = sum(r["energy_kwh"] for r in net_rows)
    net = sum(r["net_energy_kwh"] for r in net_rows)
    vals["IdlePowerW"] = f"{idle_w:.1f}"
    vals["NetPct"] = f"{net / gross * 100:.1f}"
    # Second estimator (CPU time x per-core TDP), from its own short run.
    est = read_rows(estimators)
    ratios = [float(r["ratio_cputdp_to_codecarbon"]) for r in est]
    vals["EstRows"] = str(max(int(r["n_rows"]) for r in est))
    vals["EstRatioMin"] = f"{min(ratios):.2f}"
    vals["EstRatioMax"] = f"{max(ratios):.2f}"
    for r in est:
        vals[STEMS[r["model"]] + "EstRatio"] = (
            f"{float(r['ratio_cputdp_to_codecarbon']):.2f}")
    return vals


def table_tex(models):
    """LaTeX booktabs table of per-model energy, built from the macros."""
    lines = [
        "\\begin{tabular}{lrrrrr}", "\\toprule",
        "Model & Params (M) & Mean (mWh) & \\numCILevel{}\\% CI (mWh)"
        " & J/token & Time (s) \\\\", "\\midrule",
    ]
    for m in models:
        s = "\\num" + STEMS[m]
        lines.append(
            f"\\texttt{{{m.split('/')[-1]}}} & {s}ParamsM & {s}Mean"
            f" & [{s}CILow, {s}CIHigh] & {s}PerTok & {s}Dur \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def estimator_table_tex(vals, models):
    """LaTeX table of the CPU-time x TDP / CodeCarbon ratio per model."""
    lines = ["\\begin{tabular}{lr}", "\\toprule",
             "Model & CPU-TDP / CodeCarbon \\\\", "\\midrule"]
    for m in models:
        if STEMS[m] + "EstRatio" in vals:
            lines.append(f"\\texttt{{{m.split('/')[-1]}}} "
                         f"& \\num{STEMS[m]}EstRatio \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def tex_escape(text):
    return "".join(TEX_SPECIAL.get(c, c) for c in text)


def prompts_table_tex(rows, models):
    """LaTeX table of mean energy (mWh) per prompt and model over repeats."""
    cells = {}
    for r in rows:
        cells.setdefault((r["model"], int(r["prompt_index"])), []).append(
            float(r["energy_kwh"]))
    prompts = {int(r["prompt_index"]): r["prompt"] for r in rows}
    names = " & ".join(f"\\texttt{{{m.split('/')[-1]}}}" for m in models)
    lines = [
        "\\footnotesize\\setlength{\\tabcolsep}{3pt}",
        "\\begin{tabular}{rp{4.4cm}" + "r" * len(models) + "}", "\\toprule",
        f"\\# & Prompt & {names} \\\\", "\\midrule",
    ]
    for i in sorted(prompts):
        vals = " & ".join(
            f"{statistics.fmean(cells[(m, i)]) * KWH_TO_MWH:.3f}"
            for m in models)
        lines.append(f"{i} & {tex_escape(prompts[i])} & {vals} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def render(vals, models, rows=None):
    header = "% Generated by scripts/paper_numbers.py - do not edit.\n"
    body = "".join(
        f"\\newcommand{{\\num{k}}}{{{v}}}\n" for k, v in vals.items())
    rows = read_rows(RESULTS) if rows is None else rows
    return header + body + "\n" + "\\newcommand{\\energytable}{%\n" \
        + table_tex(models) + "}\n" \
        + "\n\\newcommand{\\estimatortable}{%\n" \
        + estimator_table_tex(vals, models) + "}\n" \
        + "\n\\newcommand{\\promptstable}{%\n" \
        + prompts_table_tex(rows, models) + "}\n"


def main():
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    vals = compute()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(render(vals, cfg["models"]), encoding="utf-8", newline="\n")
    print(OUT)


if __name__ == "__main__":
    main()
