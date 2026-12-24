"""Run one generator in its own Python environment."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from importlib import import_module
from pathlib import Path

from .metrics import BUDGET, metrics
from .results import (
    FIGURE,
    PAPER,
    PRIORS,
    ROOT,
    SEEDS,
    SETTINGS,
    TASKS,
    output_path,
    recipe_sha256,
    release_manifest,
    sha256,
)


def check_asset(path, expected):
    if path.is_dir():
        digest = hashlib.sha256()
        for child in sorted(p for p in path.rglob("*") if p.is_file()):
            digest.update(child.relative_to(path).as_posix().encode())
            digest.update(child.read_bytes())
        actual = digest.hexdigest()
    else:
        actual = sha256(path)
    allowed = {expected} if isinstance(expected, str) else set(expected)
    if actual not in allowed:
        raise ValueError(f"Unexpected SHA-256 for {path}")


def check_weights(model, prior, weights):
    if model == "mango":
        from .adapters.mango import resolve_assets

        checkpoint, checkpoint_hashes, tokenizer, tokenizer_hash = resolve_assets(prior, weights)
        assets = PRIORS[prior]
        if not checkpoint.exists():
            if "public_checkpoint" in assets:
                pub = Path(weights) / assets["public_checkpoint"]
                raise FileNotFoundError(
                    f"Missing checkpoint for prior '{prior}': checked public Zenodo path "
                    f"'{pub}' and original path '{checkpoint}'."
                )
            raise FileNotFoundError(
                f"Missing checkpoint for prior '{prior}': expected '{checkpoint}'. "
                "CuMAr-trained priors (new_cumar_*) are available on request and are not in "
                "the public Zenodo archive; for public weights use a litr_prior_ablation_* "
                "prior (e.g. litr_prior_ablation_smiles_atomwise_75aug)."
            )
        if not tokenizer.exists():
            if "public_tokenizer" in assets:
                pub_tok = Path(weights) / assets["public_tokenizer"]
                raise FileNotFoundError(
                    f"Missing tokenizer for prior '{prior}': checked public Zenodo path "
                    f"'{pub_tok}' and original path '{tokenizer}'."
                )
            raise FileNotFoundError(
                f"Missing tokenizer for prior '{prior}': expected '{tokenizer}'."
            )
        check_asset(checkpoint, checkpoint_hashes)
        check_asset(tokenizer, tokenizer_hash)
    else:
        assets = release_manifest()["asset_sha256"][model]
        if model == "acegen":
            from acegen.models import models

            paths = models[SETTINGS["acegen"]["prior"]][3:5]
            for path in paths:
                check_asset(Path(path), assets[Path(path).name])
        else:
            for name, digest in assets.items():
                check_asset(weights / name, digest)


def run_cell(args, task, seed):
    from .oracle import BudgetReached, Oracle

    settings = SETTINGS[args.model]
    directory = output_path(
        args.output / task / (args.prior or FIGURE[args.model]) / f"seed_{seed:03d}"
    )
    directory.mkdir(parents=True, exist_ok=False)
    metadata = {
        "model": args.model,
        "prior": args.prior,
        "task": task,
        "seed": seed,
        "budget": args.budget,
        "settings": settings,
        "recipe_sha256": recipe_sha256(),
    }
    config = directory / "config.json"
    config.write_text(json.dumps(metadata, indent=2) + "\n")
    config_hash = sha256(config)
    oracle = Oracle(task, directory, args.budget)
    adapter = import_module(f"benchmark.adapters.{args.model}")
    try:
        adapter.run(oracle, settings, directory, args.weights, seed, args.prior)
    except BudgetReached:
        if len(oracle.scores) != args.budget:
            raise
    finally:
        oracle.close()
    result = metrics(list(oracle.scores.values()), budget=args.budget)
    result.update(config_sha256=config_hash, ledger_sha256=sha256(oracle.path))
    (directory / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(task, seed, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=FIGURE)
    parser.add_argument("--prior", choices=PRIORS)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--task", choices=TASKS)
    group.add_argument("--suite", choices=("paper", "full"))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--budget", type=int, default=BUDGET)
    parser.add_argument("--weights", type=Path, default=Path("weights"))
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    if args.model == "mango":
        args.prior = args.prior or FIGURE["mango"]
    elif args.prior:
        parser.error("--prior selects a MANGO prior only")
    if not 1 <= args.budget <= BUDGET or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use a budget of 1 to 10000 and distinct seeds")
    if any(not 0 <= seed < 2**32 for seed in args.seeds):
        parser.error("Seeds must be unsigned 32-bit integers")
    args.output = output_path(args.output)
    args.weights = args.weights.resolve()
    tasks = [args.task] if args.task else PAPER if args.suite == "paper" else TASKS
    # Keep RNGs, CUDA state and the MANGO metric registry isolated between runs.
    if len(tasks) * len(args.seeds) > 1:
        for task in tasks:
            for seed in args.seeds:
                cmd = [
                    sys.executable,
                    "-m",
                    "benchmark.run",
                    "--model",
                    args.model,
                    "--task",
                    task,
                    "--seeds",
                    str(seed),
                    "--weights",
                    str(args.weights),
                    "--output",
                    str(args.output),
                    "--budget",
                    str(args.budget),
                ]
                if args.prior:
                    cmd.extend(["--prior", args.prior])
                subprocess.run(cmd, check=True)
        return
    os.environ["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT), *filter(None, os.getenv("PYTHONPATH", "").split(os.pathsep))]
    )
    check_weights(args.model, args.prior, args.weights)
    run_cell(args, args.task, args.seeds[0])


if __name__ == "__main__":
    main()
