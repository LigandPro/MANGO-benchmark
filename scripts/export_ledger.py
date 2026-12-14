"""Rebuild one score archive from the original benchmark's oracle ledgers."""

import argparse
import csv
from pathlib import Path

import numpy as np

from benchmark.results import key, load_runs, output_path, release_manifest, sha256


def charged_scores(path):
    with path.open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["charged"].lower() == "true"]
    rows.sort(key=lambda r: int(r["unique_call_index"]))
    seen = set()
    values = []
    for i, row in enumerate(rows, 1):
        molecule = row["canonical_smiles"]
        value = float(row["final_score"])
        if (
            int(row["unique_call_index"]) != i
            or not molecule
            or molecule in seen
            or row["validity_flag"].lower() != "true"
            or not 0 <= value <= 1
        ):
            raise ValueError(f"{path}: invalid charged query at index {i}")
        seen.add(molecule)
        values.append(value)
    return np.asarray(values, dtype=np.float64)


def find_ledger(task_dir, seed, digest):
    """Match by content because source directory names vary between suites."""
    for path in task_dir.glob(f"*/seed_{seed:03d}/oracle_ledger.csv"):
        if sha256(path) == digest:
            return path
    raise ValueError(f"No matching ledger in {task_dir} for seed {seed}")


def main():
    manifest = release_manifest()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=manifest["models"])
    parser.add_argument("suite", type=Path, help="Directory containing the original task folders")
    parser.add_argument("--output", type=Path, default=Path("outputs/export"))
    args = parser.parse_args()
    output = output_path(args.output / f"{args.model}.npz")
    arrays = {}
    for row in load_runs(manifest):
        model, task, seed = key(row)
        if model != args.model:
            continue
        path = find_ledger(args.suite / task, seed, row["ledger_sha256"])
        values = charged_scores(path)
        if len(values) != row["calls"]:
            raise ValueError(f"Unexpected number of scores: {path}")
        arrays[f"{task}/{seed}"] = values
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as file:
        np.savez_compressed(file, **arrays)


if __name__ == "__main__":
    main()
