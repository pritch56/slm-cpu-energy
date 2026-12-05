#!/usr/bin/env python3
"""Measure CPU energy/CO2 of small Hugging Face models with CodeCarbon.

Usage: python experiments/run_experiment.py [--config experiments/config.json]
Writes one row per (model, prompt) to the CSV named in the config. Configs with
"schema_version": 2 (see config_v2.schema.json) also set "repeats": each
model runs every prompt that many times, with a fresh seed-determined prompt
order per repeat, and rows gain a "repeat" column. v2 configs may also give
sweep axes (max_new_tokens, torch_threads, batch_size, dtype, decoding) as
lists; they expand into a grid of cells, each axis becomes a CSV column, and
--resume skips rows already in the output CSV (any config). Rows are appended
and flushed one at a time, and each model is unloaded before the next loads.
"""
import argparse
import csv
import gc
import itertools
import json
import random
import time
from pathlib import Path
from typing import NamedTuple

from cpu_estimator import DEFAULT_TDP_W, CpuTimeEstimator

CSV_FIELDS = [
    "model", "prompt_index", "prompt", "seed",
    "duration_s", "energy_kwh", "emissions_kg", "output_chars",
    "input_tokens", "output_tokens", "cpu_time_s", "energy_cputdp_kwh",
]
CSV_FIELDS_V2 = CSV_FIELDS[:3] + ["repeat"] + CSV_FIELDS[3:]
AXES = ("max_new_tokens", "torch_threads", "batch_size", "dtype", "decoding")
CSV_FIELDS_SWEEP = CSV_FIELDS_V2 + [a for a in AXES if a != "max_new_tokens"]
CSV_FIELDS_SWEEP.insert(CSV_FIELDS_V2.index("seed") + 1, "max_new_tokens")
AXIS_DEFAULTS = {"torch_threads": None, "batch_size": 1,
                 "dtype": "fp32", "decoding": "greedy"}
REQUIRED_KEYS = ("seed", "max_new_tokens", "models", "prompts", "output")
SCHEMA_V2 = Path(__file__).resolve().parent / "config_v2.schema.json"
SCHEMA_SWEEP = Path(__file__).resolve().parent / "config_sweep.schema.json"


class Generation(NamedTuple):
    """One generation: decoded text plus the actual token counts."""
    text: str
    input_tokens: int
    output_tokens: int


def load_config(path):
    """Load and validate a JSON config."""
    with open(path, encoding="utf-8") as f:
        cfg = json.load(f)
    if cfg.get("schema_version") == 2:
        validate_v2(cfg)
        return cfg
    missing = [k for k in REQUIRED_KEYS if k not in cfg]
    if missing:
        raise ValueError(f"config missing keys: {', '.join(missing)}")
    if not 1 <= len(cfg["models"]) <= 3:
        raise ValueError("config must list 1-3 models")
    if not cfg["prompts"]:
        raise ValueError("config must list at least one prompt")
    return cfg


def validate_v2(cfg):
    """Validate a v2 config against config_v2.schema.json.

    Configs with a ``sweep_profile`` key use config_sweep.schema.json instead
    (same rules, but at least 3 models).
    """
    import jsonschema
    schema_path = SCHEMA_SWEEP if "sweep_profile" in cfg else SCHEMA_V2
    with open(schema_path, encoding="utf-8") as f:
        schema = json.load(f)
    try:
        jsonschema.validate(cfg, schema)
    except jsonschema.ValidationError as exc:
        where = ".".join(str(p) for p in exc.absolute_path) or "<root>"
        raise ValueError(f"invalid v2 config at {where}: {exc.message}")


def is_sweep(cfg):
    """True if the config uses sweep axes (a new axis key or a list)."""
    return (cfg.get("schema_version") == 2 and (
        any(a in cfg for a in AXES[1:])
        or isinstance(cfg["max_new_tokens"], list)))


def expand_grid(cfg):
    """Expand sweep axes into a list of cell dicts (cartesian product).

    Scalars are one-value axes; absent axes take AXIS_DEFAULTS. Order is
    deterministic: models outermost, then the axes in AXES order.
    """
    values = []
    for axis in AXES:
        v = cfg.get(axis, AXIS_DEFAULTS.get(axis))
        values.append(v if isinstance(v, list) else [v])
    cells = []
    for model in cfg["models"]:
        for combo in itertools.product(*values):
            cells.append({"model": model, **dict(zip(AXES, combo))})
    return cells


def cell_key(cell):
    """Hashable, string-normalised identity of a grid cell (CSV-safe)."""
    return tuple("" if cell[k] is None else str(cell[k])
                 for k in ("model",) + AXES)


def completed_cells(path, rows_per_cell):
    """Return keys of cells with all rows present in an existing sweep CSV."""
    p = Path(path)
    if not p.exists() or p.stat().st_size == 0:
        return set()
    counts = {}
    with open(p, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = tuple(row.get(k, "") for k in ("model",) + AXES)
            counts[key] = counts.get(key, 0) + 1
    return {k for k, n in counts.items() if n >= rows_per_cell}


def row_key(row):
    """String-normalised identity of one row: (model, prompt, repeat, axes).

    Works on a result row, a CSV row or a candidate dict; missing or None
    parts become "" so legacy and sweep CSVs compare consistently.
    """
    return tuple("" if row.get(k) is None else str(row.get(k))
                 for k in ("model", "prompt_index", "repeat") + AXES)


def completed_rows(path):
    """Return the row_key of every row already in an existing CSV."""
    p = Path(path)
    if not p.exists() or p.stat().st_size == 0:
        return set()
    with open(p, newline="", encoding="utf-8") as f:
        return {row_key(row) for row in csv.DictReader(f)}


def order_prompts(prompts, seed):
    """Return (index, prompt) pairs in a seed-determined order."""
    indexed = list(enumerate(prompts))
    random.Random(seed).shuffle(indexed)
    return indexed


def make_tracker(project_name):
    """Create a CodeCarbon tracker (offline: no network, no files)."""
    from codecarbon import OfflineEmissionsTracker
    return OfflineEmissionsTracker(
        project_name=project_name, country_iso_code="GBR",
        save_to_file=False, log_level="error",
    )


def make_generator(model_name, max_new_tokens, seed, torch_threads=None,
                   batch_size=1, dtype="fp32", decoding="greedy"):
    """Load a HF model on CPU and return a prompt -> Generation callable.

    batch_size copies of the prompt are generated together; token counts are
    summed over the batch. dtype is fp32, bf16 or int8 (dynamic quantisation).
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    set_seed(seed)
    if torch_threads:
        torch.set_num_threads(torch_threads)
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    model.eval()
    if dtype == "bf16":
        model = model.to(torch.bfloat16)
    elif dtype == "int8":
        model = torch.quantization.quantize_dynamic(
            model, {torch.nn.Linear}, dtype=torch.qint8)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    def generate(prompt):
        inputs = tok([prompt] * batch_size, return_tensors="pt", padding=True)
        with torch.no_grad():
            out = model.generate(
                **inputs, max_new_tokens=max_new_tokens,
                do_sample=(decoding == "sampling"),
                pad_token_id=tok.eos_token_id,
            )
        n_in = inputs["input_ids"].shape[1]
        # Count only newly generated tokens; generation may stop early at EOS.
        new_tokens = out[:, n_in:]
        return Generation(
            tok.decode(out[0], skip_special_tokens=True),
            int(n_in) * batch_size, int(new_tokens.numel()))

    def unload():
        """Drop the model so only one is resident at a time."""
        nonlocal model, tok
        model = tok = None
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    generate.unload = unload
    return generate


def run(cfg, generator_factory=None, tracker_factory=None,
        estimator_factory=None, skip_cells=frozenset(), on_cell=None,
        skip_rows=frozenset(), on_row=None):
    """Run every model (or sweep grid cell) over the ordered prompts.

    Each prompt is measured by CodeCarbon and by the CPU-time x per-core-TDP
    estimator (TDP from cfg["cpu_tdp_w"], default 65 W). Generators return
    (text, input_tokens, output_tokens), the actual token counts.

    For sweep configs each cell from expand_grid() is run in turn and rows
    carry the axis columns; cells whose cell_key is in skip_cells are not
    run. on_cell(rows) is called after each finished cell. Rows whose
    row_key is in skip_rows are not run (a cell with nothing left never loads
    its model); on_row(row) is called as each row is produced. After each cell
    the generator's optional unload() is called, even on error, so only one
    model is loaded at a time. Returns the rows produced by this call.
    """
    generator_factory = generator_factory or make_generator
    tracker_factory = tracker_factory or make_tracker
    tdp_w = cfg.get("cpu_tdp_w", DEFAULT_TDP_W)
    estimator_factory = estimator_factory or (
        lambda: CpuTimeEstimator(tdp_w=tdp_w))
    rows = []
    repeats = cfg.get("repeats")
    sweep = is_sweep(cfg)
    if sweep:
        cells = expand_grid(cfg)
    else:
        cells = [{"model": m, "max_new_tokens": cfg["max_new_tokens"]}
                 for m in cfg["models"]]
    for cell in cells:
        if sweep and cell_key(cell) in skip_cells:
            continue
        model_name = cell["model"]
        todo = []
        for repeat in range(repeats or 1):
            # Repeat 0 keeps the legacy order; later repeats reshuffle.
            ordered = order_prompts(cfg["prompts"], cfg["seed"] + repeat)
            for idx, prompt in ordered:
                ident = dict(cell) if sweep else {"model": model_name}
                ident["prompt_index"] = idx
                ident["repeat"] = repeat if repeats else None
                if row_key(ident) not in skip_rows:
                    todo.append((repeat, idx, prompt))
        if not todo:
            continue
        if sweep:
            generate = generator_factory(
                model_name, cell["max_new_tokens"], cfg["seed"],
                torch_threads=cell["torch_threads"],
                batch_size=cell["batch_size"], dtype=cell["dtype"],
                decoding=cell["decoding"])
        else:
            generate = generator_factory(
                model_name, cell["max_new_tokens"], cfg["seed"])
        cell_rows = []
        try:
            for repeat, idx, prompt in todo:
                tracker = tracker_factory(f"{model_name}#{idx}")
                estimator = estimator_factory()
                start = time.perf_counter()
                tracker.start()
                estimator.start()
                try:
                    text, n_in, n_out = generate(prompt)
                finally:
                    estimator.stop()
                    emissions = tracker.stop()
                duration = time.perf_counter() - start
                data = getattr(tracker, "final_emissions_data", None)
                row = {
                    "model": model_name,
                    "prompt_index": idx,
                    "prompt": prompt,
                    "seed": cfg["seed"],
                    "duration_s": round(duration, 6),
                    "energy_kwh": getattr(data, "energy_consumed", 0.0),
                    "emissions_kg": (
                        emissions if emissions is not None else 0.0),
                    "output_chars": len(text),
                    "input_tokens": n_in,
                    "output_tokens": n_out,
                    "cpu_time_s": round(estimator.cpu_time_s, 6),
                    "energy_cputdp_kwh": estimator.energy_kwh,
                }
                if repeats:
                    row["repeat"] = repeat
                if sweep:
                    for axis in AXES:
                        row[axis] = cell[axis]
                cell_rows.append(row)
                if on_row:
                    on_row(row)
        finally:
            unload = getattr(generate, "unload", None)
            if unload:
                unload()
        rows.extend(cell_rows)
        if on_cell:
            on_cell(cell_rows)
    return rows


def csv_fields(rows):
    if rows and "dtype" in rows[0]:
        return CSV_FIELDS_SWEEP
    return CSV_FIELDS_V2 if rows and "repeat" in rows[0] else CSV_FIELDS


def write_csv(rows, path, append=False):
    """Write rows to path; append=True adds to an existing file's rows."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    has_header = append and p.exists() and p.stat().st_size > 0
    with open(p, "a" if append else "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields(rows))
        if not has_header:
            writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="experiments/config.json")
    parser.add_argument(
        "--resume", action="store_true",
        help="keep finished (model, prompt, repeat) rows in the output CSV "
             "and run only the rest")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    out = Path(cfg["output"])
    skip = set()
    if args.resume:
        skip = completed_rows(out)
    elif out.exists():
        out.unlink()
    # Append and flush every row so an interruption loses at most one row.
    rows = run(cfg, skip_rows=skip,
               on_row=lambda r: write_csv([r], out, append=True))
    print(f"Wrote {len(rows)} rows to {cfg['output']} "
          f"({len(skip)} rows already complete)")

if __name__ == "__main__":
    main()
