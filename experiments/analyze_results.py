"""Turn results.csv into the tables and figures used in the paper.

Usage: python experiments/analyze_results.py [results.csv] [out_dir] [idle.csv]
Defaults: results/results.csv -> results/analysis/; if
results/idle_baseline.csv exists, net energy (energy minus idle power x
duration) columns are added.
Scaling analysis: python experiments/analyze_results.py --scaling
[phase3.csv] [out_dir] fits log-log energy and CO2 per token vs model size
by family (default out: paper/generated/).
Output is deterministic: rows are sorted, numbers are formatted with fixed
precision, the bootstrap is seeded, and figure metadata carries no
timestamps or version strings.
"""
import csv
import json
import math
import random
import re
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = ROOT / "results" / "results.csv"
DEFAULT_OUTPUT = ROOT / "results" / "analysis"
DEFAULT_IDLE = ROOT / "results" / "idle_baseline.csv"
J_PER_KWH = 3.6e6
BOOTSTRAP_SEED = 20251026
BOOTSTRAP_RESAMPLES = 2000
CI_LEVEL = 0.95
# Legacy CSVs (no output_tokens column) used max_new_tokens=32 and did not
# record the realised token count, so energy per token falls back to this
# nominal length for them. Newer CSVs use the actual per-row output_tokens.
DEFAULT_TOKENS_PER_OUTPUT = 32
# Total parameter counts (sum of p.numel() over the HF checkpoints).
MODEL_PARAMS = {
    "sshleifer/tiny-gpt2": 102_714,
    "distilgpt2": 81_912_576,
    "gpt2": 124_439_808,
    "EleutherAI/pythia-70m": 70_426_624,
    "EleutherAI/pythia-160m": 162_322_944,
    "HuggingFaceTB/SmolLM2-135M": 134_515_008,
    "HuggingFaceTB/SmolLM2-360M": 361_821_120,
    "Qwen/Qwen2.5-0.5B": 494_032_768,
    "EleutherAI/pythia-410m": 405_334_016,
}

# Scaling analysis (phase 3).
DEFAULT_PHASE3 = ROOT / "results" / "phase3" / "results_phase3.csv"
DEFAULT_SCALING_OUT = ROOT / "paper" / "generated"
# Two-sided 95% Student-t critical values for df = 1..30; beyond that the
# normal quantile with a Cornish-Fisher correction is used (stdlib only).
T975 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262,
        2.228, 2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101,
        2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052,
        2.048, 2.045, 2.042]
FAMILY_PREFIXES = [("pythia", "pythia"), ("opt-", "opt"), ("gpt2", "gpt2"),
                   ("tiny-gpt2", "gpt2"), ("distilgpt2", "gpt2"),
                   ("smollm", "smollm"), ("qwen", "qwen"),
                   ("tinyllama", "llama"), ("phi-", "phi")]
GPT2_NOMINAL = {"gpt2": 124e6, "gpt2-medium": 355e6, "gpt2-large": 774e6,
                "gpt2-xl": 1.5e9}
SCALING_METRICS = [("energy_per_token_j", "Energy per token (J)"),
                   ("co2_per_token_g", "CO2 per token (g)")]
SCALING_FIELDS = ["metric", "family", "dtype", "n_models", "slope",
                  "slope_ci95_low", "slope_ci95_high", "intercept", "r2"]
PRECISION_NOTE = """\
# fp32 vs bf16 note

Energy and CO2 per token are fitted separately for each numeric precision
and never pooled across precisions. The primary phase 3 fits use fp32 (the
precision policy in the phase 3 config). On CPUs without native bf16
arithmetic, bf16 weights are upcast or emulated, which can make bf16 slower
and more energy-hungry rather than cheaper, so a bf16 point is not
comparable with an fp32 point of the same model.
"""

TABLE_FIELDS = ["model", "n_prompts", "total_energy_kwh", "mean_energy_kwh",
                "std_energy_kwh", "mean_duration_s", "total_emissions_kg",
                "mean_energy_per_char_j"]
NET_FIELDS = ["total_net_energy_kwh", "mean_net_energy_kwh"]


def load(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["prompt_index"] = int(r["prompt_index"])
        for k in ("duration_s", "energy_kwh", "emissions_kg"):
            r[k] = float(r[k])
        r["output_chars"] = int(r["output_chars"])
        for k in ("input_tokens", "output_tokens"):
            if r.get(k) not in (None, ""):
                r[k] = int(r[k])
    return sorted(rows, key=lambda r: (r["model"], r["prompt_index"]))


def load_idle_power_w(path):
    """Mean idle power (W) from an idle-baseline CSV: total energy / time."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"{path} has no idle measurements")
    energy = sum(float(r["energy_kwh"]) for r in rows)
    seconds = sum(float(r["duration_s"]) for r in rows)
    if seconds <= 0:
        raise ValueError(f"{path} has non-positive total duration")
    return energy * J_PER_KWH / seconds


def add_net_energy(rows, idle_power_w):
    """Set r["net_energy_kwh"] = energy - idle_power * duration"""
    for r in rows:
        idle_kwh = idle_power_w * r["duration_s"] / J_PER_KWH
        r["net_energy_kwh"] = r["energy_kwh"] - idle_kwh
    return rows


def summarize(rows):
    """Per-model summary rows, sorted by model name."""
    by_model = {}
    for r in rows:
        by_model.setdefault(r["model"], []).append(r)
    out = []
    for model in sorted(by_model):
        rs = by_model[model]
        e = [r["energy_kwh"] for r in rs]
        net = {}
        if "net_energy_kwh" in rs[0]:
            n = [r["net_energy_kwh"] for r in rs]
            net = {"total_net_energy_kwh": sum(n),
                   "mean_net_energy_kwh": statistics.fmean(n)}
        out.append({
            **net,
            "model": model,
            "n_prompts": len(rs),
            "total_energy_kwh": sum(e),
            "mean_energy_kwh": statistics.fmean(e),
            "std_energy_kwh": statistics.stdev(e) if len(e) > 1 else 0.0,
            "mean_duration_s": statistics.fmean(r["duration_s"] for r in rs),
            "total_emissions_kg": sum(r["emissions_kg"] for r in rs),
            "mean_energy_per_char_j": statistics.fmean(
                r["energy_kwh"] * J_PER_KWH / max(r["output_chars"], 1)
                for r in rs),
        })
    return out


def bootstrap_ci(values, n_resamples=BOOTSTRAP_RESAMPLES, level=CI_LEVEL,
                 seed=BOOTSTRAP_SEED):
    """Percentile bootstrap CI of the mean: (mean, low, high).

    A fresh seeded generator is used per call, so the result depends only on
    the values (in the order given), never on other models or call order.
    """
    values = list(values)
    if not values:
        raise ValueError("bootstrap_ci needs at least one value")
    mean = statistics.fmean(values)
    if len(values) == 1:
        return mean, mean, mean
    rng = random.Random(seed)
    n = len(values)
    means = sorted(statistics.fmean(rng.choices(values, k=n))
                   for _ in range(n_resamples))
    alpha = (1 - level) / 2
    low = means[math.floor(alpha * (n_resamples - 1))]
    high = means[math.ceil((1 - alpha) * (n_resamples - 1))]
    return mean, low, high


def energy_per_token_j(energy_kwh, tokens=DEFAULT_TOKENS_PER_OUTPUT):
    """Joules per generated token for an energy in kWh."""
    if tokens <= 0:
        raise ValueError("tokens must be positive")
    return energy_kwh * J_PER_KWH / tokens


def fit_energy_vs_params(points):
    """OLS fit of log10(energy) on log10(params) from (params, energy) pairs.

    Returns {"slope", "intercept", "r2", "n"}; slope is the scaling exponent
    (energy ~ params**slope). None with fewer than two usable points or no
    spread in parameter count.
    """
    pts = [(p, e) for p, e in points if p > 0 and e > 0]
    x = [math.log10(p) for p, _ in pts]
    y = [math.log10(e) for _, e in pts]
    if len(set(x)) < 2:
        return None
    slope, intercept = statistics.linear_regression(x, y)
    r2 = statistics.correlation(x, y) ** 2 if len(set(y)) > 1 else 1.0
    return {"slope": slope, "intercept": intercept, "r2": r2, "n": len(pts)}


STATS_FIELDS = ["model", "n_runs", "params", "mean_energy_kwh",
                "ci95_low_kwh", "ci95_high_kwh", "mean_energy_per_token_j",
                "ci95_low_per_token_j", "ci95_high_per_token_j"]
FIT_FIELDS = ["slope", "intercept", "r2", "n_models"]


def model_stats(rows, tokens=DEFAULT_TOKENS_PER_OUTPUT):
    """Per-model mean energy, bootstrap CI and energy per output token.

    Uses each row's actual output_tokens when every row of the model has it;
    otherwise falls back to the nominal `tokens` per output.
    """
    by_model = {}
    for r in rows:
        by_model.setdefault(r["model"], []).append(r)
    out = []
    for model in sorted(by_model):
        rs = by_model[model]
        mean, low, high = bootstrap_ci([r["energy_kwh"] for r in rs])
        actual = all(isinstance(r.get("output_tokens"), int)
                     and r["output_tokens"] > 0 for r in rs)
        if actual:
            # Per-row J/token from the realised output token count.
            pt_mean, pt_low, pt_high = bootstrap_ci(
                [energy_per_token_j(r["energy_kwh"], r["output_tokens"])
                 for r in rs])
        else:
            pt_mean, pt_low, pt_high = (energy_per_token_j(v, tokens)
                                        for v in (mean, low, high))
        out.append({
            "model": model,
            "n_runs": len(rs),
            "params": MODEL_PARAMS.get(model, ""),
            "mean_energy_kwh": mean,
            "ci95_low_kwh": low,
            "ci95_high_kwh": high,
            "mean_energy_per_token_j": pt_mean,
            "ci95_low_per_token_j": pt_low,
            "ci95_high_per_token_j": pt_high,
        })
    return out


def fit_from_stats(stats):
    return fit_energy_vs_params(
        [(s["params"], s["mean_energy_kwh"]) for s in stats
         if s["params"] != ""])


def fmt(v):
    return v if isinstance(v, (int, str)) else f"{v:.6e}"


def t_crit(df):
    """Two-sided 95% Student-t critical value."""
    if df < 1:
        raise ValueError("need at least 1 degree of freedom")
    if df <= len(T975):
        return T975[df - 1]
    z = statistics.NormalDist().inv_cdf(0.975)
    return z + (z ** 3 + z) / (4 * df) + (
        5 * z ** 5 + 16 * z ** 3 + 3 * z) / (96 * df ** 2)


def ols_ci(x, y):
    """OLS y = a + b*x with 95% CIs on slope, intercept and the mean line.

    Returns a dict with slope/intercept (+ _low/_high), r2, n, df and a
    band(x0) callable giving the CI of the mean response at x0. None with
    fewer than three points or no spread in x.
    """
    n = len(x)
    if n < 3 or len(set(x)) < 2:
        return None
    mx, my = statistics.fmean(x), statistics.fmean(y)
    sxx = sum((v - mx) ** 2 for v in x)
    slope = sum((a - mx) * (b - my) for a, b in zip(x, y)) / sxx
    icpt = my - slope * mx
    sse = sum((b - (icpt + slope * a)) ** 2 for a, b in zip(x, y))
    sst = sum((b - my) ** 2 for b in y)
    df = n - 2
    s2 = sse / df
    t = t_crit(df)
    se_b = math.sqrt(s2 / sxx)
    se_a = math.sqrt(s2 * (1 / n + mx ** 2 / sxx))

    def band(x0):
        h = t * math.sqrt(s2 * (1 / n + (x0 - mx) ** 2 / sxx))
        mid = icpt + slope * x0
        return mid - h, mid + h

    return {"slope": slope, "slope_low": slope - t * se_b,
            "slope_high": slope + t * se_b, "intercept": icpt,
            "intercept_low": icpt - t * se_a,
            "intercept_high": icpt + t * se_a,
            "r2": 1 - sse / sst if sst > 0 else 1.0, "n": n, "df": df,
            "band": band}


def model_family(model):
    name = model.split("/")[-1].lower()
    for prefix, fam in FAMILY_PREFIXES:
        if name.startswith(prefix):
            return fam
    return name.split("-")[0]


def nominal_params(model):
    """Parameter count parsed from the model name, or None.

    Fallback for models missing from MODEL_PARAMS and without a `params`
    column; the value is nominal (e.g. 'pythia-1.4b' -> 1.4e9).
    """
    name = model.split("/")[-1].lower()
    if name in GPT2_NOMINAL:
        return int(GPT2_NOMINAL[name])
    sizes = re.findall(r"(\d+(?:\.\d+)?)([mb])(?![a-z])", name)
    if not sizes:
        return None
    num, unit = sizes[-1]
    return int(float(num) * (1e6 if unit == "m" else 1e9))


def roster_params(model):
    """Nominal params_b from the phase 3 roster, or None.

    Last-resort fallback for models whose name carries no size
    (e.g. 'microsoft/phi-2'), so they are not silently dropped from fits.
    """
    try:
        roster = json.loads((ROOT / "experiments" / "models_phase3.json")
                            .read_text(encoding="utf-8"))["models"]
    except (OSError, ValueError, KeyError):
        return None
    for m in roster:
        if m.get("model") == model and m.get("params_b"):
            return int(round(float(m["params_b"]) * 1e9))
    return None


def model_params(model, row_params=None):
    if row_params not in (None, ""):
        return int(float(row_params))
    return (MODEL_PARAMS.get(model) or nominal_params(model)
            or roster_params(model))


def per_token_points(rows, tokens=DEFAULT_TOKENS_PER_OUTPUT):
    """Per (model, dtype): mean energy (J) and CO2 (g) per output token."""
    groups = {}
    for r in rows:
        groups.setdefault((r["model"], r.get("dtype") or "fp32"),
                          []).append(r)
    out = []
    for (model, dtype), rs in sorted(groups.items()):
        toks = [r["output_tokens"] if isinstance(r.get("output_tokens"), int)
                and r["output_tokens"] > 0 else tokens for r in rs]
        e = [energy_per_token_j(r["energy_kwh"], t) for r, t in zip(rs, toks)]
        c = [r["emissions_kg"] * 1000 / t for r, t in zip(rs, toks)]
        out.append({"model": model, "family": model_family(model),
                    "dtype": dtype, "n_runs": len(rs),
                    "params": model_params(model, rs[0].get("params")),
                    "energy_per_token_j": statistics.fmean(e),
                    "co2_per_token_g": statistics.fmean(c)})
    return out


def scaling_fits(points):
    """Log-log fits per (metric, dtype, family) plus a pooled 'all' family.

    Groups with fewer than three sized models are skipped.
    """
    out = []
    for metric, _ in SCALING_METRICS:
        for dtype in sorted({p["dtype"] for p in points}):
            for fam in sorted({p["family"] for p in points}) + ["all"]:
                pts = [p for p in points if p["dtype"] == dtype
                       and (fam == "all" or p["family"] == fam)
                       and p["params"] and p[metric] > 0]
                fit = ols_ci([math.log10(p["params"]) for p in pts],
                             [math.log10(p[metric]) for p in pts])
                if fit:
                    out.append({"metric": metric, "family": fam,
                                "dtype": dtype, "fit": fit})
    return out


def write_scaling_tables(fits, out_dir):
    csv_path = out_dir / "table_scaling_fits.csv"
    md_path = out_dir / "table_scaling_fits.md"
    tex_path = out_dir / "table_scaling_fits.tex"
    recs = [[f["metric"], f["family"], f["dtype"], f["fit"]["n"],
             f["fit"]["slope"], f["fit"]["slope_low"],
             f["fit"]["slope_high"], f["fit"]["intercept"], f["fit"]["r2"]]
            for f in fits]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(SCALING_FIELDS)
        for r in recs:
            w.writerow([v if isinstance(v, (int, str)) else f"{v:.6f}"
                        for v in r])
    md = ["| " + " | ".join(SCALING_FIELDS) + " |",
          "|" + "---|" * len(SCALING_FIELDS)]
    tex = ["\\begin{tabular}{lllrrrrrr}", "\\hline",
           " & ".join(h.replace("_", "\\_") for h in SCALING_FIELDS)
           + " \\\\", "\\hline"]
    for r in recs:
        cells = [v if isinstance(v, str) else str(v) if isinstance(v, int)
                 else f"{v:.3f}" for v in r]
        md.append("| " + " | ".join(cells) + " |")
        tex.append(" & ".join(c.replace("_", "\\_") for c in cells)
                   + " \\\\")
    tex += ["\\hline", "\\end{tabular}"]
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")
    tex_path.write_text("\n".join(tex) + "\n", encoding="utf-8",
                        newline="\n")
    return [csv_path, md_path, tex_path]


def write_precision_note(points, out_dir):
    """fp32 vs bf16 note; adds a per-model ratio table when both exist."""
    by = {}
    for p in points:
        by.setdefault(p["model"], {})[p["dtype"]] = p
    lines = [PRECISION_NOTE.rstrip("\n"), ""]
    both = [(m, d["bf16"], d["fp32"]) for m, d in sorted(by.items())
            if "bf16" in d and "fp32" in d]
    if both:
        lines += ["| model | bf16/fp32 energy per token |", "|---|---|"]
        lines += [f"| {m} | "
                  f"{b['energy_per_token_j'] / f['energy_per_token_j']:.3f} |"
                  for m, b, f in both]
    else:
        dtypes = ", ".join(sorted({p["dtype"] for p in points}))
        lines.append(f"This dataset contains a single precision ({dtypes}), "
                     "so no bf16/fp32 ratio is available.")
    path = out_dir / "note_precision.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return path


def fig_scaling(points, fits, metric, label, out_dir):
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    cmap = plt.get_cmap("tab10")
    for i, fam in enumerate(sorted({p["family"] for p in points})):
        pts = [p for p in points if p["family"] == fam and p["params"]
               and p["dtype"] == "fp32" and p[metric] > 0]
        if not pts:
            continue
        ax.scatter([p["params"] for p in pts], [p[metric] for p in pts],
                   color=cmap(i), s=18, label=fam)
        f = next((f for f in fits if f["metric"] == metric
                  and f["family"] == fam and f["dtype"] == "fp32"), None)
        if not f:
            continue
        lo = math.log10(min(p["params"] for p in pts))
        hi = math.log10(max(p["params"] for p in pts))
        xs = [lo + (hi - lo) * k / 20 for k in range(21)]
        fit = f["fit"]
        gx = [10 ** v for v in xs]
        ax.plot(gx, [10 ** (fit["intercept"] + fit["slope"] * v)
                     for v in xs], color=cmap(i), lw=1)
        bands = [fit["band"](v) for v in xs]
        ax.fill_between(gx, [10 ** b[0] for b in bands],
                        [10 ** b[1] for b in bands], color=cmap(i),
                        alpha=0.15, lw=0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Parameters (log scale)")
    ax.set_ylabel(f"{label} (log scale)")
    ax.set_title(f"{label} vs model size (fp32, 95% CI bands)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    return save_fig(fig, out_dir / f"fig_scaling_{metric}.png")


def run_scaling(input_csv=DEFAULT_PHASE3, out_dir=DEFAULT_SCALING_OUT):
    """Fit log-log scaling by family; write tables, figures and a note."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    points = per_token_points(load(input_csv))
    fits = scaling_fits(points)
    paths = write_scaling_tables(fits, out_dir)
    paths.append(write_precision_note(points, out_dir))
    for metric, label in SCALING_METRICS:
        paths.append(fig_scaling(points, fits, metric, label, out_dir))
    return paths


def write_table(summary, out_dir):
    fields = TABLE_FIELDS + (NET_FIELDS if "mean_net_energy_kwh" in summary[0]
                             else [])
    csv_path = out_dir / "table_energy_by_model.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(fields)
        for s in summary:
            w.writerow([fmt(s[k]) for k in fields])
    md_path = out_dir / "table_energy_by_model.md"
    lines = ["| " + " | ".join(fields) + " |",
             "|" + "---|" * len(fields)]
    for s in summary:
        lines.append("| " + " | ".join(str(fmt(s[k])) for k in fields)
                     + " |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return [csv_path, md_path]


def write_stats(stats, fit, out_dir):
    csv_path = out_dir / "table_stats_by_model.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(STATS_FIELDS)
        for s in stats:
            w.writerow([fmt(s[k]) for k in STATS_FIELDS])
    fit_path = out_dir / "fit_energy_vs_params.csv"
    with open(fit_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(FIT_FIELDS)
        if fit:
            w.writerow([fmt(fit["slope"]), fmt(fit["intercept"]),
                        fmt(fit["r2"]), fit["n"]])
    return [csv_path, fit_path]


def save_fig(fig, path):
    fig.savefig(path, dpi=150, metadata={"Software": None})
    plt.close(fig)
    return path


def fig_total_energy(summary, out_dir):
    fig, ax = plt.subplots(figsize=(6, 4))
    names = [s["model"].split("/")[-1] for s in summary]
    ax.bar(names, [s["total_energy_kwh"] for s in summary], color="#4c72b0")
    ax.set_yscale("log")
    ax.set_ylabel("Total energy over all prompts (kWh, log scale)")
    ax.set_title("CPU inference energy by model")
    fig.tight_layout()
    return save_fig(fig, out_dir / "fig_total_energy_by_model.png")


def fig_energy_per_prompt(rows, out_dir):
    fig, ax = plt.subplots(figsize=(6, 4))
    for model in sorted({r["model"] for r in rows}):
        rs = [r for r in rows if r["model"] == model]
        ax.plot([r["prompt_index"] for r in rs],
                [r["energy_kwh"] for r in rs], marker="o",
                label=model.split("/")[-1])
    ax.set_yscale("log")
    ax.set_xlabel("Prompt index")
    ax.set_ylabel("Energy (kWh, log scale)")
    ax.set_title("Energy per prompt")
    ax.legend()
    fig.tight_layout()
    return save_fig(fig, out_dir / "fig_energy_per_prompt.png")


def fig_energy_vs_params(stats, fit, out_dir):
    fig, ax = plt.subplots(figsize=(6, 4))
    pts = [s for s in stats if s["params"] != ""]
    xs = [s["params"] for s in pts]
    ys = [s["mean_energy_kwh"] for s in pts]
    err = [[s["mean_energy_kwh"] - s["ci95_low_kwh"] for s in pts],
           [s["ci95_high_kwh"] - s["mean_energy_kwh"] for s in pts]]
    ax.errorbar(xs, ys, yerr=err, fmt="o", color="#4c72b0", capsize=3)
    if fit:
        line = [10 ** (fit["intercept"] + fit["slope"] * math.log10(v))
                for v in (min(xs), max(xs))]
        ax.plot([min(xs), max(xs)], line, color="#c44e52",
                label=f"slope {fit['slope']:.2f}, R2 {fit['r2']:.2f}")
        ax.legend()
    if pts:
        ax.set_xscale("log")
        ax.set_yscale("log")
    ax.set_xlabel("Parameters (log scale)")
    ax.set_ylabel("Mean energy per prompt (kWh, log scale)")
    ax.set_title("Energy vs model size (95% bootstrap CI)")
    fig.tight_layout()
    return save_fig(fig, out_dir / "fig_energy_vs_params.png")


def run(input_csv=DEFAULT_INPUT, out_dir=DEFAULT_OUTPUT,
        idle_csv=DEFAULT_IDLE):
    """Write tables/figures; adds net-energy columns if idle_csv exists."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = load(input_csv)
    if idle_csv and Path(idle_csv).exists():
        add_net_energy(rows, load_idle_power_w(idle_csv))
    summary = summarize(rows)
    stats = model_stats(rows)
    fit = fit_from_stats(stats)
    return (write_table(summary, out_dir) + write_stats(stats, fit, out_dir)
            + [fig_total_energy(summary, out_dir),
               fig_energy_per_prompt(rows, out_dir),
               fig_energy_vs_params(stats, fit, out_dir)])


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "--scaling":
        for p in run_scaling(*args[1:3]):
            print(p)
        sys.exit(0)
    for p in run(*args[:3]):
        print(p)
