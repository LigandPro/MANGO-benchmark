import csv
import select
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("rdkit")
from rdkit import Chem

from benchmark.oracle import BudgetReached, Oracle
from benchmark.results import TASKS
from benchmark.tasks import DESCRIPTORS, score


def test_legacy_scores():
    seen = set()
    with Path(__file__).with_name("reference.csv").open() as f:
        for task, text, expected in list(csv.reader(f))[1:]:
            observed = score(task, Chem.MolFromSmiles(text))
            assert observed == pytest.approx(float(expected), abs=1e-12), (task, text)
            seen.add(task)
    assert seen == {t for t in TASKS if not t.startswith("qsar_")}


def test_cache_crossing_and_reload(tmp_path):
    queries = []
    oracle = Oracle("qed", tmp_path, 3)

    def counted(mol):
        queries.append(Chem.MolToSmiles(mol))
        return 0.4

    oracle.evaluate = counted
    assert oracle(["", None, "invalid", "OCC", "CCO"]) == [0, 0, 0, 0.4, 0.4]
    with pytest.raises(BudgetReached):
        oracle(["CCO", "CO", "OC", "CC", "C"])
    assert queries == ["CCO", "CO", "CC"]
    other = Oracle("qed", tmp_path, 3)
    assert other.scores == oracle.scores
    with pytest.raises(BudgetReached):
        other(["C"])


def test_stereoisomers_and_separate_runs(tmp_path):
    oracle = Oracle("qed", tmp_path)
    oracle(["C[C@@H](F)N", "C[C@H](F)N"])
    assert len(oracle.scores) == 2
    assert not Oracle("qed", tmp_path / "other").scores


def test_backend_failure_is_not_a_zero(tmp_path):
    oracle = Oracle("qed", tmp_path)

    def fail(mol):
        raise RuntimeError("scorer unavailable")

    oracle.evaluate = fail
    with pytest.raises(RuntimeError, match="unavailable"):
        oracle(["CC"])
    assert not oracle.scores


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_descriptor_cannot_be_clipped_to_a_reward(tmp_path, monkeypatch, invalid):
    monkeypatch.setitem(DESCRIPTORS, "qed", lambda mol: invalid)
    oracle = Oracle("qed", tmp_path)
    with pytest.raises(ValueError, match="Non-finite"):
        oracle(["CC"])
    assert not oracle.scores


def test_unknown_aggregation_does_not_fall_back_to_mean(monkeypatch):
    monkeypatch.setitem(TASKS["qed"], "aggregation", "unknown")
    with pytest.raises(ValueError, match="aggregation"):
        score("qed", Chem.MolFromSmiles("CC"))


def test_qsar_cache_and_logical_budget(monkeypatch, tmp_path):
    calls = []

    def predict(self, text):
        calls.append(text)
        return 0.75

    monkeypatch.setattr(Oracle, "_qsar", predict)
    oracle = Oracle("qsar_jnk3", tmp_path, 2)
    assert oracle(["OCC", "CCO", "CO"]) == [0.75, 0.75, 0.75]
    assert calls == ["CCO", "CO"]


def test_worker_failure_after_a_reply_is_not_success(tmp_path):
    oracle = Oracle("qsar_jnk3", tmp_path)
    oracle.worker = subprocess.Popen(
        [sys.executable, "-c", "input(); print(0.25); raise SystemExit(7)"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    assert oracle(["C"]) == [0.25]
    with pytest.raises(subprocess.CalledProcessError) as error:
        oracle.close()
    assert error.value.returncode == 7
    oracle.close()


def test_unresponsive_worker_is_reaped(tmp_path, monkeypatch):
    oracle = Oracle("qsar_jnk3", tmp_path)
    worker = subprocess.Popen(
        [sys.executable, "-c", "input(); input()"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    oracle.worker = worker
    monkeypatch.setattr(select, "select", lambda *_: ([], [], []))
    with pytest.raises(TimeoutError):
        try:
            oracle(["C"])
        finally:
            oracle.close()
    assert worker.returncode is not None and not oracle.scores
