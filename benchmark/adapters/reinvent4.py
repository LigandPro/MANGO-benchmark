"""REINVENT4 starts a fresh ExternalProcess scorer for each batch."""

import json
import os
import subprocess
import sys
from pathlib import Path

from benchmark.oracle import BudgetReached, Oracle


def configuration(settings, weights, seed):
    # REINVENT4 4.7.15 falls back to the TOML seed when the CLI seed is zero.
    prior = json.dumps(str(weights / settings["prior"]))
    return f"""run_type = "staged_learning"
device = "cuda"
seed = {seed}
json_out_config = "_staged_learning.json"

[parameters]
summary_csv_prefix = "reinvent4_summary"
use_checkpoint = false
purge_memories = true
prior_file = {prior}
agent_file = {prior}
batch_size = {settings["batch_size"]}
unique_sequences = true
randomize_smiles = true

[learning_strategy]
type = "dap"
sigma = {settings["sigma"]}
rate = {settings["lr"]}

[inception]
memory_size = {settings["memory_size"]}
sample_size = {settings["sample_size"]}

[[stage]]
chkpt_file = "current.chkpt"
termination = "simple"
max_score = 1.0
min_steps = 0
max_steps = {settings["steps"]}

[stage.scoring]
type = "arithmetic_mean"
parallel = 1

[[stage.scoring.component]]
[stage.scoring.component.ExternalProcess]
[[stage.scoring.component.ExternalProcess.endpoint]]
name = "benchmark_task_oracle"
weight = 1.0
params.executable = {json.dumps(sys.executable)}
params.args = "-m benchmark.adapters.reinvent4"
params.property = "score"
"""


def run(oracle, settings, directory, weights, seed, prior):
    config = directory / "staged_learning.toml"
    config.write_text(configuration(settings, weights, seed))
    env = dict(
        os.environ,
        MANGO_LEDGER=str(directory),
        MANGO_TASK=oracle.task,
        MANGO_BUDGET=str(oracle.budget),
    )
    process = subprocess.run(
        [sys.executable, "-m", "reinvent.Reinvent", "-d", "cuda", str(config)],
        env=env,
        cwd=directory,
        check=False,
    )
    oracle.scores = Oracle(oracle.task, directory, oracle.budget).scores
    # An unhandled ExternalProcess error exits the pinned Python CLI with 1.
    if (
        process.returncode == 1
        and (directory / "budget.stop").is_file()
        and len(oracle.scores) == oracle.budget
    ):
        return
    process.check_returncode()


def score_batch():
    directory = Path(os.environ["MANGO_LEDGER"])
    oracle = Oracle(os.environ["MANGO_TASK"], directory, int(os.environ["MANGO_BUDGET"]))
    try:
        scores = oracle([line.strip() for line in sys.stdin])
    except BudgetReached:
        scores = None
    finally:
        oracle.close()
    if scores is None:
        (directory / "budget.stop").touch()
        return 3
    print(json.dumps({"version": 1, "payload": {"score": scores}}))
    return 0


if __name__ == "__main__":
    sys.exit(score_batch())
