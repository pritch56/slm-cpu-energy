"""Phase 2 sweep analysis: one table and one figure per axis (KAN-115).

Usage: python experiments/analyze_phase2.py [sweep.csv ...] [--out DIR]
                                            [--fit CSV ...] [--agreement CSV ...]
                                            [--lengths CSV]
                                            [--allow-partial]
Defaults: results/phase2/results_sweep.csv -> results/analysis_phase2/.
Several CSVs are concatenated (later files must not repeat a row key).

Per axis (output tokens, input tokens, threads, batch, dtype, decoding) it
writes table_<axis>.csv/.md (mean energy with bootstrap CI and energy per
output token, by model and axis level) and fig_<axis>.png. It also writes
the size-vs-energy fit (needs EXPECTED_MODELS models unless --allow-partial)
and the per-row agreement between the CodeCarbon and CPU-time x TDP
estimators. Output is deterministic (seeded bootstrap, fixed precision, no
timestamps), like analyze_results.py whose helpers it reuses.
"""
import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))

import analyze_results as ar  # noqa: E402

plt = ar.plt

DEFAULT_INPUT = ROOT / "results" / "phase2" / "results_sweep.csv"
DEFAULT_OUTPUT = ROOT / "results" / "analysis_phase2"
EXPECTED_MODELS = 9
# Estimators agree on a row when their ratio is within this factor.
AGREEMENT_FACTOR = 2.0
NEEDED = ("model", "prompt_index", "energy_kwh", "energy_cputdp_kwh",
          "input_tokens", "output_tokens")
# axis name -> (CSV column, numeric?, label). The first two are measured
# per row; the rest are the sweep columns written by run_experiment.py.
AXES = {
    "output_tokens": ("max_new_tokens", True, "Output tokens (max_new_tokens)"),
    "input_tokens": ("input_tokens", True, "Input tokens"),
    "threads": ("torch_threads", True, "Torch threads"),
    "batch": ("batch_size", True, "Batch size"),
    "dtype": ("dtype", False, "Data type"),
    "decoding": ("decoding", False, "Decoding"),
    # Set only on input-length sweep rows, from the prompt set (load_lengths).
    "input_length": ("input_target", True, "Input length target (tokens)"),
    "task": ("task", False, "Task type"),
}
LENGTH_AXES = ("input_length", "task")
PROMPT_SET = ROOT / "experiments" / "prompts_phase2.json"
AXIS_FIELDS = ["model", "level", "n_rows", "mean_energy_kwh", "ci95_low_kwh",
               "ci95_high_kwh", "mean_energy_per_token_j",
               "mean_cputdp_kwh"]
AGREE_FIELDS = ["model", "prompt_index", "repeat", "cell", "codecarbon_kwh",
                "cputdp_kwh", "ratio_cputdp_to_codecarbon", "agrees"]
SUMMARY_FIELDS = ["model", "n_rows", "n_agree", "share_agree",
                  "median_ratio"]
FIT_FIELDS = ar.FIT_FIELDS


def load(paths):
    """Read sweep CSVs into typed rows, sorted for determinism."""
    rows = []
    for path in paths:
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            missing = [c for c in NEEDED if c not in (reader.fieldnames or [])]
            if missing:
                raise ValueError(f"{path} lacks columns {', '.join(missing)}")
            rows.extend(reader)
    for r in rows:
        r["prompt_index"] = int(r["prompt_index"])
        r["energy_kwh"] = float(r["energy_kwh"])
        # Blank where the second estimator was not logged (v2 rows).
        r["energy_cputdp_kwh"] = float(r["energy_cputdp_kwh"] or "nan")
        for k in ("input_tokens", "output_tokens"):
            r[k] = int(r[k])
    return sorted(rows, key=lambda r: (
        r["model"], _cell(r), r["prompt_index"], r.get("repeat", "")))


def load_fit(paths):
    """Rows for the size fit: only model and CodeCarbon energy are needed, so
    v2 rows without token counts or a second estimator are usable."""
    rows = []
    for path in paths:
        with open(path, newline="", encoding="utf-8") as f:
            rows += [{"model": r["model"], "energy_kwh": float(r["energy_kwh"])}
                     for r in csv.DictReader(f)]
    return rows


def _cell(r):
    """Sweep cell of a row as a stable string (blank axes are skipped)."""
    parts = [f"{col}={r[col]}" for col, _, _ in AXES.values()
             if col in r and col not in ("input_tokens",) and r[col] != ""]
    return ";".join(sorted(set(parts)))


def axis_value(r, axis):
    """Level of `axis` for a row: a number for numeric axes, else a string."""
    col, numeric, _ = AXES[axis]
    v = r.get(col, "")
    if v in (None, ""):
        return None
    return float(v) if numeric else v


def axis_rows(rows, axis):
    """Rows that carry the axis, others dropped (axis not in this sweep)."""
    return [r for r in rows if axis_value(r, axis) is not None]


def axis_table(rows, axis):
    """Per (model, level) stats for one axis, sorted by model then level.

    Levels of numeric axes sort numerically. Energy per token uses each
    row's realised output_tokens, so batches compare fairly.
    """
    groups = {}
    for r in axis_rows(rows, axis):
        groups.setdefault((r["model"], axis_value(r, axis)), []).append(r)
    out = []
    for (model, level) in sorted(groups, key=lambda k: (k[0], k[1])):
        rs = groups[(model, level)]
        mean, low, high = ar.bootstrap_ci([r["energy_kwh"] for r in rs])
        per_tok = statistics.fmean(
            ar.energy_per_token_j(r["energy_kwh"], r["output_tokens"])
            for r in rs if r["output_tokens"] > 0) if any(
                r["output_tokens"] > 0 for r in rs) else float("nan")
        out.append({
            "model": model,
            "level": _level_str(level),
            "n_rows": len(rs),
            "mean_energy_kwh": mean,
            "ci95_low_kwh": low,
            "ci95_high_kwh": high,
            "mean_energy_per_token_j": per_tok,
            "mean_cputdp_kwh": statistics.fmean(
                r["energy_cputdp_kwh"] for r in rs),
        })
    return out


def _level_str(level):
    return str(int(level)) if isinstance(level, float) and level == int(
        level) else str(level)


def estimator_agreement(rows, factor=AGREEMENT_FACTOR):
    """One record per input row comparing the two energy estimators."""
    out = []
    for r in rows:
        cc, td = r["energy_kwh"], r["energy_cputdp_kwh"]
        ratio = td / cc if cc > 0 else float("nan")
        out.append({
            "model": r["model"],
            "prompt_index": r["prompt_index"],
            "repeat": r.get("repeat", ""),
            "cell": _cell(r),
            "codecarbon_kwh": cc,
            "cputdp_kwh": td,
            "ratio_cputdp_to_codecarbon": ratio,
            "agrees": int(not math.isnan(ratio)
                          and 1 / factor <= ratio <= factor),
        })
    return out


def agreement_summary(agreement):
    """Per-model share of rows where the estimators agree."""
    by_model = {}
    for a in agreement:
        by_model.setdefault(a["model"], []).append(a)
    out = []
    for model in sorted(by_model):
        rs = by_model[model]
        ratios = [a["ratio_cputdp_to_codecarbon"] for a in rs
                  if not math.isnan(a["ratio_cputdp_to_codecarbon"])]
        n_agree = sum(a["agrees"] for a in rs)
        out.append({
            "model": model,
            "n_rows": len(rs),
            "n_agree": n_agree,
            "share_agree": n_agree / len(rs),
            "median_ratio": (statistics.median(ratios) if ratios
                             else float("nan")),
        })
    return out


def size_fit(rows, expected=EXPECTED_MODELS, params=None):
    """(stats, fit) of mean energy vs parameters over all models in rows.

    Raises ValueError unless exactly `expected` models with known parameter
    counts are present (expected=None skips the check).
    """
    params = ar.MODEL_PARAMS if params is None else params
    by_model = {}
    for r in rows:
        by_model.setdefault(r["model"], []).append(r["energy_kwh"])
    unknown = sorted(m for m in by_model if m not in params)
    if unknown:
        raise ValueError(f"no parameter count for: {', '.join(unknown)}")
    if expected is not None and len(by_model) != expected:
        raise ValueError(
            f"size fit needs {expected} models, found {len(by_model)}")
    stats = []
    for model in sorted(by_model):
        mean, low, high = ar.bootstrap_ci(by_model[model])
        stats.append({"model": model, "params": params[model],
                      "mean_energy_kwh": mean, "ci95_low_kwh": low,
                      "ci95_high_kwh": high})
    return stats, ar.fit_from_stats(stats)


def _write_csv(path, fields, records):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(fields)
        for rec in records:
            w.writerow([_fmt(rec[k]) for k in fields])
    return path


def _fmt(v):
    return v if isinstance(v, (int, str)) else ar.fmt(v)


def _write_md(path, fields, records):
    lines = ["| " + " | ".join(fields) + " |", "|" + "---|" * len(fields)]
    for rec in records:
        lines.append("| " + " | ".join(str(_fmt(rec[k])) for k in fields)
                     + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return path


def write_axis(rows, axis, out_dir):
    table = axis_table(rows, axis)
    paths = [_write_csv(out_dir / f"table_{axis}.csv", AXIS_FIELDS, table),
             _write_md(out_dir / f"table_{axis}.md", AXIS_FIELDS, table)]
    paths.append(fig_axis(table, axis, out_dir))
    return paths


def fig_axis(table, axis, out_dir):
    """Mean energy (with CI) versus the axis level, one line per model."""
    numeric = AXES[axis][1]
    fig, ax = plt.subplots(figsize=(6, 4))
    for model in sorted({t["model"] for t in table}):
        ts = [t for t in table if t["model"] == model]
        xs = [float(t["level"]) for t in ts] if numeric else list(
            range(len(ts)))
        ys = [t["mean_energy_kwh"] for t in ts]
        err = [[t["mean_energy_kwh"] - t["ci95_low_kwh"] for t in ts],
               [t["ci95_high_kwh"] - t["mean_energy_kwh"] for t in ts]]
        ax.errorbar(xs, ys, yerr=err, marker="o", capsize=3,
                    label=model.split("/")[-1])
        if not numeric:
            ax.set_xticks(xs)
            ax.set_xticklabels([t["level"] for t in ts])
    if table:
        ax.set_yscale("log")
        ax.legend()
    ax.set_xlabel(AXES[axis][2])
    ax.set_ylabel("Mean energy per prompt (kWh, log scale)")
    ax.set_title(f"Energy vs {AXES[axis][2].lower()}")
    fig.tight_layout()
    return ar.save_fig(fig, out_dir / f"fig_{axis}.png")


def write_fit(stats, fit, out_dir):
    csv_path = out_dir / "table_size_fit_models.csv"
    fields = ["model", "params", "mean_energy_kwh", "ci95_low_kwh",
              "ci95_high_kwh"]
    _write_csv(csv_path, fields, stats)
    fit_path = out_dir / "fit_size_vs_energy.csv"
    with open(fit_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(FIT_FIELDS)
        if fit:
            w.writerow([ar.fmt(fit["slope"]), ar.fmt(fit["intercept"]),
                        ar.fmt(fit["r2"]), fit["n"]])
    fig_path = ar.fig_energy_vs_params(
        [{**s, "params": s["params"]} for s in stats], fit, out_dir)
    final = out_dir / "fig_size_vs_energy.png"
    Path(fig_path).replace(final)
    return [csv_path, fit_path, final]


def write_agreement(agreement, out_dir):
    rows_path = _write_csv(out_dir / "table_estimator_agreement_rows.csv",
                           AGREE_FIELDS, agreement)
    summary = agreement_summary(agreement)
    return [rows_path,
            _write_csv(out_dir / "table_estimator_agreement.csv",
                       SUMMARY_FIELDS, summary),
            _write_md(out_dir / "table_estimator_agreement.md",
                      SUMMARY_FIELDS, summary)]


def load_lengths(path, prompt_set=PROMPT_SET):
    """Input-length sweep rows tagged with their prompt's target and task.

    The sweep config lists the prompt set's prompts in order, so a row's
    prompt_index indexes into prompt_set["prompts"].
    """
    prompts = json.loads(Path(prompt_set).read_text(encoding="utf-8"))[
        "prompts"]
    rows = load([path])
    for r in rows:
        meta = prompts[r["prompt_index"]]
        if _norm(meta["text"]) != _norm(r["prompt"]):
            raise ValueError(f"{path}: prompt {r['prompt_index']} does not "
                             "match the prompt set")
        r["input_target"], r["task"] = str(meta["target_tokens"]), meta["task"]
    return rows


def _norm(text):
    """Prompt text without line-ending or edge-whitespace differences (the
    sweep CSV was written on Windows, so its newlines are CRLF)."""
    return text.replace("\r\n", "\n").strip()


def run(inputs=(DEFAULT_INPUT,), out_dir=DEFAULT_OUTPUT,
        expected_models=EXPECTED_MODELS, params=None, fit_inputs=None,
        agreement_inputs=None, lengths=None):
    """Write every table and figure; returns the list of paths written.

    Each axis is analysed only on the input files that vary it, so a sweep's
    fixed settings (e.g. 16 tokens in a threads sweep) never leak into another
    axis's table. fit_inputs and agreement_inputs (default: inputs) feed the
    size fit and the estimator agreement. lengths is the input-length sweep CSV; when given, its prompt
    targets and tasks replace the raw input_tokens axis, whose per-count
    levels would otherwise mix every sweep's prompts.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sources = [load([path]) for path in inputs]
    if lengths:
        sources.append(load_lengths(lengths))
    rows = [r for src in sources for r in src]
    fit_rows = load_fit(fit_inputs) if fit_inputs else rows
    stats, fit = size_fit(fit_rows, expected_models, params)
    paths = []
    for axis in AXES:
        if lengths and axis == "input_tokens":
            continue
        swept = [r for src in sources
                 if len({axis_value(r, axis) for r in axis_rows(src, axis)}) > 1
                 for r in src]
        if swept:
            paths += write_axis(swept, axis, out_dir)
    paths += write_fit(stats, fit, out_dir)
    agree_rows = load(agreement_inputs) if agreement_inputs else rows
    paths += write_agreement(estimator_agreement(agree_rows), out_dir)
    return paths


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("inputs", nargs="*", type=Path, default=[DEFAULT_INPUT])
    p.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--fit", type=Path, nargs="+",
                   help="CSVs for the size fit (default: the inputs)")
    p.add_argument("--agreement", type=Path, nargs="+",
                   help="CSVs for estimator agreement (default: the inputs)")
    p.add_argument("--lengths", type=Path,
                   help="input-length/task-type sweep CSV (prompts_phase2.json)")
    p.add_argument("--allow-partial", action="store_true",
                   help=f"fit however many models are present, not {EXPECTED_MODELS}")
    args = p.parse_args(argv)
    for path in run(args.inputs, args.out,
                    None if args.allow_partial else EXPECTED_MODELS,
                    fit_inputs=args.fit, agreement_inputs=args.agreement,
                    lengths=args.lengths):
        print(path)


if __name__ == "__main__":
    main()
