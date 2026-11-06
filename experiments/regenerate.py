"""Regenerate results.csv, tables and figures with one command.

    python experiments/regenerate.py [--config experiments/config_full.json]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_results  # noqa: E402
import run_experiment  # noqa: E402


def main(argv=None, out_dir=analyze_results.DEFAULT_OUTPUT):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="experiments/config_full.json")
    args = parser.parse_args(argv)
    cfg = run_experiment.load_config(args.config)
    run_experiment.main(["--config", args.config])
    return analyze_results.run(cfg["output"], out_dir)


if __name__ == "__main__":
    for p in main():
        print(p)
