#!/usr/bin/env python3
"""Write hardware/OS/Python/package versions to a JSON file."""
import json
import os
import platform
import sys
from importlib import metadata

PACKAGES = ("codecarbon", "transformers", "torch", "pytest", "flake8")


def collect():
    versions = {}
    for pkg in PACKAGES:
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            versions[pkg] = None
    return {
        "os": platform.platform(),
        "machine": platform.machine(),
        "cpu": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "python": sys.version.split()[0],
        "packages": versions,
    }


def main(argv=None):
    out = (argv or sys.argv[1:] or ["results/environment.json"])[0]
    info = collect()
    with open(out, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
        f.write("\n")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
