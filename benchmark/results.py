"""All panels use the same five optimization seeds and the same run table."""

import csv
import hashlib
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import yaml

from .metrics import BUDGET, INTERVAL

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SEEDS = range(5)
EXCLUDED = "guacamol_valsartan_smarts"
TASKS = yaml.safe_load((ROOT / "configs/tasks.yaml").read_text())
PRIORS = yaml.safe_load((ROOT / "configs/priors.yaml").read_text())
SETTINGS = yaml.safe_load((ROOT / "configs/models.yaml").read_text())
PAPER = tuple(t for t in TASKS if t != EXCLUDED)
FIGURE = {
    "mango": "new_cumar_2M",
    "acegen": "acegen_gru",
    "reinvent4": "reinvent4_replay",
    "drugex": "drugex_lstm_chembl31_native_batching",
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def recipe_sha256():
    """Identify local scoring, adapters and settings, including uncommitted edits."""
    digest = hashlib.sha256()
    for pattern in ("benchmark/**/*.py", "configs/*.yaml", "patches/*.patch"):
        for path in sorted(ROOT.glob(pattern)):
            digest.update(f"{path.relative_to(ROOT).as_posix()}:{sha256(path)}\n".encode())
    return digest.hexdigest()


def release_manifest():
    manifest = json.loads((RESULTS / "manifest.json").read_text())
    protocol = {
        "budget": BUDGET,
        "frequency": INTERVAL,
        "seeds": list(SEEDS),
        "excluded_from_paper": EXCLUDED,
    }
    for name, value in protocol.items():
        if manifest[name] != value:
            raise ValueError(f"Unexpected release protocol: {name}")
    models = PRIORS.keys() | set(FIGURE.values())
    if sorted(manifest["models"]) != sorted(models):
        raise ValueError("Release model list does not match the configured generators")
    assets = manifest["asset_sha256"]
    if assets.keys() != FIGURE.keys() - {"mango"} or not all(assets.values()):
        raise ValueError("Missing external generator assets")
    files = {"runs.csv", "summary.csv"} | {f"trajectories/{model}.npz" for model in models}
    if manifest["sha256"].keys() != files:
        raise ValueError("Incomplete or unexpected release checksums")
    return manifest


def checked_file(manifest, name):
    path = RESULTS / name
    if sha256(path) != manifest["sha256"][name]:
        raise ValueError(f"Checksum mismatch: {name}")
    return path


def output_path(path):
    path = path.resolve()
    if path.is_relative_to(RESULTS.resolve()):
        raise ValueError("Choose an output path outside the archived results")
    return path


def read_csv(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def read_ledger(path):
    """Restore the paid query order shared by the runtime and the collector."""
    scores = {}
    with path.open(newline="") as file:
        reader = csv.reader(file, strict=True)
        if next(reader, None) != ["call", "smiles", "score"]:
            raise ValueError(f"Invalid ledger header in {path}")
        for i, (call, smiles, raw) in enumerate(reader, 1):
            value = float(raw)
            if not smiles.strip() or smiles in scores or call != str(i) or not 0 <= value <= 1:
                raise ValueError(f"Invalid query {i} in {path}")
            scores[smiles] = value
    return scores


def write_csv(path, rows):
    with output_path(path).open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def key(row):
    seed = row["seed"]
    if type(seed) is not int:
        raise ValueError(f"Expected an integer seed, got {seed!r}")
    return row["model"], row["task"], seed


def validate(rows, models, tasks=TASKS):
    if not rows:
        raise ValueError("Cannot summarize an empty run table")
    expected = set(itertools.product(models, tasks, SEEDS))
    found = {key(row) for row in rows}
    if len(found) != len(rows) or found != expected:
        raise ValueError(
            f"Run coverage: {len(rows) - len(found)} duplicate, "
            f"{len(expected - found)} missing, {len(found - expected)} extra"
        )


def load_runs(manifest=None):
    manifest = manifest or release_manifest()
    rows = read_csv(checked_file(manifest, "runs.csv"))
    for row in rows:
        row["seed"] = int(row["seed"])
        row["calls"] = int(row["calls"])
        if not 0 < row["calls"] <= BUDGET or row["budget_reached"] != str(row["calls"] == BUDGET):
            raise ValueError(f"Inconsistent query count for {key(row)}")
        row["budget_reached"] = row["calls"] == BUDGET
        for field in ("auc1", "top1", "auc10", "top10", "auc100", "top100"):
            row[field] = float(row[field])
            if not 0 <= row[field] <= 1:
                raise ValueError(f"Invalid {field} for {key(row)}")
    validate(rows, manifest["models"])
    return rows


def summarize(rows, *, include_full=True):
    """Sum tasks within each seed before measuring variation across seeds."""
    by_model = defaultdict(list)
    for row in rows:
        by_model[row["model"]].append(row)
    validate(rows, by_model, TASKS if include_full else PAPER)
    summary = []
    panels = (PAPER, TASKS) if include_full else (PAPER,)
    for panel in panels:
        for model, records in sorted(by_model.items()):
            selected = [r for r in records if r["task"] in panel]
            item = {"tasks": len(panel), "model": model}
            for metric in ("auc10", "top10"):
                sums = [math.fsum(r[metric] for r in selected if r["seed"] == s) for s in SEEDS]
                item[f"sum_{metric}_mean"] = mean(sums)
                item[f"sum_{metric}_sd"] = stdev(sums)
            item["complete"] = sum(r["calls"] == BUDGET for r in selected)
            item["runs"] = len(selected)
            summary.append(item)
    return summary
