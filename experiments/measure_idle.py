#!/usr/bin/env python3
"""Measure idle-machine energy with CodeCarbon for a fixed duration.

Usage: python experiments/measure_idle.py [--duration S | --match results.csv]
                                          [--output results/idle_baseline.csv]
--match sets the duration to the summed duration_s of an experiment CSV, so
the idle window is as long as the experiment. Writes one row:
duration_s, energy_kwh, power_w (mean idle power).
"""
import argparse
import csv
import time
from pathlib import Path

from run_experiment import make_tracker

IDLE_FIELDS = ["duration_s", "energy_kwh", "power_w"]
J_PER_KWH = 3.6e6


def experiment_duration(path):
    with open(path, newline="", encoding="utf-8") as f:
        return sum(float(r["duration_s"]) for r in csv.DictReader(f))


def measure(duration_s, tracker_factory=None, sleep=time.sleep):
    """Run the tracker over an idle window; return the baseline row."""
    tracker = (tracker_factory or make_tracker)("idle-baseline")
    start = time.perf_counter()
    tracker.start()
    try:
        sleep(duration_s)
    finally:
        tracker.stop()
    elapsed = time.perf_counter() - start
    energy = getattr(getattr(tracker, "final_emissions_data", None),
                     "energy_consumed", 0.0)
    return {"duration_s": round(elapsed, 6), "energy_kwh": energy,
            "power_w": energy * J_PER_KWH / elapsed if elapsed else 0.0}


def write_csv(row, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=IDLE_FIELDS)
        w.writeheader()
        w.writerow(row)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--duration", type=float)
    g.add_argument("--match", default="results/results.csv")
    p.add_argument("--output", default="results/idle_baseline.csv")
    args = p.parse_args(argv)
    duration = args.duration or experiment_duration(args.match)
    row = measure(duration)
    write_csv(row, args.output)
    print(f"Idle {row['duration_s']:.1f} s, {row['power_w']:.2f} W "
          f"-> {args.output}")


if __name__ == "__main__":
    main()
