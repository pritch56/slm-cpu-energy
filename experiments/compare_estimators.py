"""Compare CodeCarbon energy with the CPU-time x per-core-TDP estimator.

Usage: python experiments/compare_estimators.py [results.csv] [out_dir]
Defaults: results/results_estimators.csv -> results/analysis/
Writes estimator_comparison.csv and .md (one row per model, sorted).
"""
import csv
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = ROOT / "results" / "results_estimators.csv"
DEFAULT_OUTPUT = ROOT / "results" / "analysis"
NEEDED = ("model", "energy_kwh", "energy_cputdp_kwh", "cpu_time_s",
          "duration_s")
TABLE_FIELDS = ["model", "n_rows", "mean_codecarbon_kwh", "mean_cputdp_kwh",
                "ratio_cputdp_to_codecarbon", "mean_cpu_time_s",
                "mean_duration_s"]


def load(path):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = [c for c in NEEDED if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(
                f"{path} lacks columns {', '.join(missing)}; "
                "re-run run_experiment.py to log both estimators")
        rows = list(reader)
    for r in rows:
        for k in NEEDED[1:]:
            r[k] = float(r[k])
    return rows


def compare(rows):
    """Per-model comparison rows, sorted by model name."""
    by_model = {}
    for r in rows:
        by_model.setdefault(r["model"], []).append(r)
    out = []
    for model in sorted(by_model):
        rs = by_model[model]
        cc = statistics.fmean(r["energy_kwh"] for r in rs)
        td = statistics.fmean(r["energy_cputdp_kwh"] for r in rs)
        out.append({
            "model": model,
            "n_rows": len(rs),
            "mean_codecarbon_kwh": cc,
            "mean_cputdp_kwh": td,
            "ratio_cputdp_to_codecarbon": td / cc if cc else float("nan"),
            "mean_cpu_time_s": statistics.fmean(r["cpu_time_s"] for r in rs),
            "mean_duration_s": statistics.fmean(r["duration_s"] for r in rs),
        })
    return out


def _fmt(row):
    return {
        "model": row["model"],
        "n_rows": str(row["n_rows"]),
        "mean_codecarbon_kwh": f"{row['mean_codecarbon_kwh']:.6e}",
        "mean_cputdp_kwh": f"{row['mean_cputdp_kwh']:.6e}",
        "ratio_cputdp_to_codecarbon":
            f"{row['ratio_cputdp_to_codecarbon']:.3f}",
        "mean_cpu_time_s": f"{row['mean_cpu_time_s']:.4f}",
        "mean_duration_s": f"{row['mean_duration_s']:.4f}",
    }


def write_tables(table, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    formatted = [_fmt(r) for r in table]
    csv_path = out_dir / "estimator_comparison.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=TABLE_FIELDS)
        w.writeheader()
        w.writerows(formatted)
    md_path = out_dir / "estimator_comparison.md"
    lines = ["| " + " | ".join(TABLE_FIELDS) + " |",
             "|" + "---|" * len(TABLE_FIELDS)]
    lines += ["| " + " | ".join(r[k] for k in TABLE_FIELDS) + " |"
              for r in formatted]
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return [csv_path, md_path]


def run(path=DEFAULT_INPUT, out_dir=DEFAULT_OUTPUT):
    return write_tables(compare(load(path)), out_dir)


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    path = args[0] if args else DEFAULT_INPUT
    out_dir = args[1] if len(args) > 1 else DEFAULT_OUTPUT
    for p in run(path, out_dir):
        print(p)


if __name__ == "__main__":
    main()
