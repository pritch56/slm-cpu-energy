"""Turn results.csv into the tables and figures used in the paper.

Usage: python experiments/analyze_results.py [results.csv] [out_dir] [idle.csv]
Defaults: results/results.csv -> results/analysis/; if
results/idle_baseline.csv exists, net energy (energy minus idle power x
duration) columns are added.
Output is deterministic: rows are sorted, numbers are formatted with fixed
precision, the bootstrap is seeded, and figure metadata carries no
timestamps or version strings.
"""
import csv
import math
import random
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
}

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
    for p in run(*args[:3]):
        print(p)
