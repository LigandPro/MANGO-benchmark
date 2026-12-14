"""Recompute all endpoints and task sums without importing any generator."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from benchmark.metrics import BUDGET, metrics
from benchmark.results import (
    FIGURE,
    PRIORS,
    SETTINGS,
    checked_file,
    key,
    load_runs,
    output_path,
    read_csv,
    read_ledger,
    recipe_sha256,
    release_manifest,
    sha256,
    summarize,
    write_csv,
)


def compare(actual, expected, context):
    for field, value in actual.items():
        if isinstance(value, float):
            matches = math.isclose(value, float(expected[field]), rel_tol=0.0, abs_tol=1e-12)
        else:
            matches = str(value) == str(expected[field])
        if not matches:
            raise ValueError(f"{context} {field}: computed {value}, expected {expected[field]}")


def recompute(reference, manifest):
    rows = []
    for model in manifest["models"]:
        path = checked_file(manifest, f"trajectories/{model}.npz")
        with np.load(path, allow_pickle=False) as data:
            selected = [r for r in reference if r["model"] == model]
            keys = {f"{r['task']}/{r['seed']}" for r in selected}
            if len(data.files) != len(selected) or set(data.files) != keys:
                raise ValueError(f"Archive coverage mismatch: {model}")
            for row in selected:
                _, task, seed = key(row)
                scores = data[f"{task}/{seed}"]
                if scores.shape != (row["calls"],) or scores.dtype != np.float64:
                    raise ValueError(f"Invalid trajectory: {key(row)}")
                values = metrics(scores.tolist())
                compare(values, row, key(row))
                rows.append({**row, **values})
    return rows


def verify_release(summary_only):
    manifest = release_manifest()
    rows = load_runs(manifest)
    if not summary_only:
        rows = recompute(rows, manifest)
    summary = summarize(rows)
    expected = read_csv(checked_file(manifest, "summary.csv"))
    for row, target in zip(summary, expected, strict=True):
        compare(row, target, row["model"])
    return rows, summary


def collect(directory, *, suite):
    """Collect fresh runs after checking their settings and query order."""
    rows = []
    recipe = recipe_sha256()
    for folder in sorted(directory.glob("*/*/seed_*")):
        path = folder / "config.json"
        config = json.loads(path.read_text())
        if config["budget"] != BUDGET:
            raise ValueError(f"Unexpected budget in {path}")
        generator, prior = config["model"], config["prior"]
        valid_prior = prior in PRIORS if generator == "mango" else prior is None
        if generator not in FIGURE or not valid_prior:
            raise ValueError(f"Invalid generator or prior in {path}")
        model = prior or FIGURE[generator]
        seed = config["seed"]
        if (
            type(seed) is not int
            or folder != directory / config["task"] / model / f"seed_{seed:03d}"
        ):
            raise ValueError(f"Run identity does not match {folder}")
        if config["settings"] != SETTINGS[generator]:
            raise ValueError(f"Unexpected settings for {model} in {path}")
        if config.get("recipe_sha256") != recipe:
            raise ValueError(f"Different benchmark recipe in {path}; use the original checkout")
        ledger = path.with_name("oracle_ledger.csv")
        values = metrics(list(read_ledger(ledger).values()))
        hashes = {"config_sha256": sha256(path), "ledger_sha256": sha256(ledger)}
        recorded = json.loads(path.with_name("metrics.json").read_text())
        compare({**values, **hashes}, recorded, path)
        rows.append({"model": model, "task": config["task"], "seed": seed, **hashes, **values})
    if not rows:
        raise ValueError(f"No runs found in {directory}")
    return rows, summarize(rows, include_full=suite == "full")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--suite", choices=("paper", "full"), help="Expected panel for --from-runs")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--summary-only", action="store_true", help="Skip trajectory integration")
    modes.add_argument("--from-runs", type=Path, help="Collect a fresh 24- or 25-task suite")
    args = parser.parse_args()
    if bool(args.from_runs) != bool(args.suite):
        parser.error("Specify --from-runs and --suite together")
    if args.from_runs:
        rows, summary = collect(args.from_runs, suite=args.suite)
        output = args.output or Path("outputs/rerun")
    else:
        rows, summary = verify_release(args.summary_only)
        output = args.output or Path("outputs/reproduced")
    output_path(output).mkdir(parents=True, exist_ok=True)
    write_csv(output / "runs.csv", rows)
    write_csv(output / "summary.csv", summary)
    source = "CSV rows" if args.summary_only else "trajectories"
    print(f"Verified {len(rows)} {source} and {len(summary)} panel summaries")
    print(
        "24 tasks                               Sum AUC Top-10     Sum terminal Top-10   Full runs"
    )
    for r in summary:
        if r["tasks"] == 24:
            print(
                f"{r['model']:39} {r['sum_auc10_mean']:.3f} ± {r['sum_auc10_sd']:.3f}     "
                f"{r['sum_top10_mean']:.3f} ± {r['sum_top10_sd']:.3f}       "
                f"{r['complete']}/{r['runs']}"
            )


if __name__ == "__main__":
    main()
