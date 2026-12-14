"""One budget per (model, task, seed). Every adapter submits batches here."""

import csv
import math
import os
import select
import subprocess
import sys
from functools import partial

from rdkit import Chem

from .metrics import BUDGET
from .results import read_ledger
from .tasks import TASKS, score


class BudgetReached(Exception):
    """The paid prefix is durable. Do not train on a partial reward vector."""


class Oracle:
    def __init__(self, task, directory, budget=BUDGET):
        self.task = task
        self.budget = budget
        self.path = directory / "oracle_ledger.csv"
        self.scores = read_ledger(self.path) if self.path.exists() else {}
        if len(self.scores) > budget:
            raise ValueError("Existing ledger exceeds the requested budget")
        self.evaluate = partial(score, task)
        self.worker = None

    def _qsar(self, smiles):
        if self.worker is None:
            name = TASKS[self.task]["components"][0]["oracle_name"]
            self.worker = subprocess.Popen(
                [
                    os.environ.get("TDC_PYTHON", sys.executable),
                    "-u",
                    "-m",
                    "benchmark.tdc_worker",
                    name,
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
            )
        print(smiles, file=self.worker.stdin, flush=True)
        if not select.select([self.worker.stdout], [], [], 120)[0]:
            self.worker.kill()
            raise TimeoutError("TDC worker did not return a score within 120 seconds")
        reply = self.worker.stdout.readline()
        if not reply:
            raise RuntimeError("TDC worker exited without a score")
        return float(reply)

    def __call__(self, batch):
        if len(self.scores) >= self.budget:
            raise BudgetReached
        rewards = []
        with self.path.open("a", newline="") as f:
            writer = csv.writer(f)
            if f.tell() == 0:
                writer.writerow(["call", "smiles", "score"])
            for text in batch:
                mol = Chem.MolFromSmiles(text or "")
                if mol is None or not mol.GetNumAtoms():
                    rewards.append(0.0)
                    continue
                key = Chem.MolToSmiles(mol)
                if key not in self.scores:
                    if len(self.scores) == self.budget:
                        raise BudgetReached
                    value = self._qsar(key) if self.task.startswith("qsar_") else self.evaluate(mol)
                    if not math.isfinite(value) or not 0 <= value <= 1:
                        raise ValueError(f"Out-of-range oracle score {value}")
                    self.scores[key] = value
                    writer.writerow([len(self.scores), key, value])
                rewards.append(self.scores[key])
        return rewards

    def close(self):
        worker, self.worker = self.worker, None
        if worker is None:
            return
        with worker:
            worker.stdin.close()
            try:
                status = worker.wait(timeout=30)
            except subprocess.TimeoutExpired:
                worker.kill()
                raise
        # Preserve the original scoring error if cleanup follows a failed query.
        if status and sys.exc_info()[0] is None:
            raise subprocess.CalledProcessError(status, worker.args)
