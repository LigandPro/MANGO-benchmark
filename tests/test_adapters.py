import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from benchmark.adapters.mango import configure
from benchmark.results import ROOT, recipe_sha256, sha256
from benchmark.run import check_asset

SETTINGS = yaml.safe_load((ROOT / "configs/models.yaml").read_text())


def test_mango_controls(tmp_path):
    path = configure(SETTINGS["mango"], "new_cumar_2M", tmp_path, Path("weights"), 4)
    cfg = yaml.safe_load(path.read_text())
    assert cfg["model"]["agent_ckpt"] == cfg["model"]["prior_ckpt"]
    assert cfg["rl"]["learning_rate"] == 0.0007
    assert cfg["diversity"]["use_experience_replay"]
    assert cfg["diversity"]["replay_capacity"] == 1000
    assert cfg["diversity"]["replay_sample_every_n_steps"] == 10
    assert cfg["seed"] == 4


def test_directory_hash(tmp_path):
    (tmp_path / "x").write_text("abc")
    digest = hashlib.sha256(b"xabc").hexdigest()
    check_asset(tmp_path, digest)
    (tmp_path / "x").write_text("xyz")
    with pytest.raises(ValueError):
        check_asset(tmp_path, digest)


@pytest.mark.parametrize("seed", [0, 4])
def test_reinvent_toml_preserves_seed(seed):
    pytest.importorskip("rdkit")
    from benchmark.adapters.reinvent4 import configuration

    text = configuration(SETTINGS["reinvent4"], Path("weights"), seed)
    assert f"seed = {seed}" in text.split("[parameters]")[0].splitlines()


@pytest.mark.parametrize("returncode, calls", [(1, 1), (-9, 2), (2, 2)])
def test_reinvent_failure_is_not_a_budget_stop(tmp_path, monkeypatch, returncode, calls):
    pytest.importorskip("rdkit")
    from benchmark.adapters import reinvent4

    oracle = reinvent4.Oracle("qed", tmp_path, 2)
    oracle(["C", "CO"][:calls])
    (tmp_path / "budget.stop").touch()
    monkeypatch.setattr(
        subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, returncode)
    )
    with pytest.raises(subprocess.CalledProcessError):
        reinvent4.run(oracle, SETTINGS["reinvent4"], tmp_path, tmp_path, 0, None)


def test_reinvent_external_process(tmp_path):
    pytest.importorskip("rdkit")
    env = dict(
        os.environ,
        MANGO_LEDGER=str(tmp_path),
        MANGO_TASK="qed",
        MANGO_BUDGET="3",
        PYTHONPATH=str(ROOT),
    )

    def send(batch):
        return subprocess.run(
            [sys.executable, "-m", "benchmark.adapters.reinvent4"],
            env=env,
            cwd=tmp_path,
            text=True,
            input=batch,
            capture_output=True,
            check=False,
        )

    first = send("OCC\nCCO")
    assert first.returncode == 0, first.stderr
    a, b = json.loads(first.stdout)["payload"]["score"]
    assert 0 < a == b
    second = send("CCO\nCC\nCO\nC")
    assert second.returncode == 3 and not second.stdout
    assert (tmp_path / "budget.stop").is_file()
    assert len((tmp_path / "oracle_ledger.csv").read_text().splitlines()) == 4


def test_launcher_from_other_directory(tmp_path, monkeypatch):
    pytest.importorskip("rdkit")
    from benchmark import run
    from benchmark.adapters import mango

    def fake(oracle, *args):
        oracle(["CO", "OC", "CC", "CCC"])
        pytest.fail("invalid gradient step")

    monkeypatch.setattr(mango, "run", fake)
    monkeypatch.setattr(run, "check_weights", lambda *_: None)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        ["benchmark", "--model", "mango", "--task", "qed", "--seeds", "1", "--budget", "2"],
    )
    run.main()
    cell = next(tmp_path.rglob("metrics.json")).parent
    result = json.loads((cell / "metrics.json").read_text())
    assert result["config_sha256"] == sha256(cell / "config.json")
    assert result["ledger_sha256"] == sha256(cell / "oracle_ledger.csv")
    assert json.loads((cell / "config.json").read_text())["recipe_sha256"] == recipe_sha256()
    assert result["calls"] == 2 and result["budget_reached"]
    with pytest.raises(FileExistsError):
        run.main()


def test_public_zenodo_weights_layout(tmp_path, monkeypatch):
    from benchmark import run
    from benchmark.adapters import mango

    priors = yaml.safe_load((ROOT / "configs/priors.yaml").read_text())
    guacamol_priors = [k for k in priors if k.startswith("litr_prior_ablation_")]
    assert len(guacamol_priors) == 15
    for name in guacamol_priors:
        assert "public_checkpoint" in priors[name]
        assert "public_checkpoint_sha256" in priors[name]
        assert "public_tokenizer" in priors[name]

    prior = "litr_prior_ablation_smiles_atomwise_75aug"
    pub_ckpt = tmp_path / priors[prior]["public_checkpoint"]
    pub_ckpt.parent.mkdir(parents=True)
    pub_ckpt.write_bytes(b"weights-only-ckpt")
    pub_tok = tmp_path / priors[prior]["public_tokenizer"]
    pub_tok.mkdir(parents=True)
    (pub_tok / "config.json").write_text("{}")

    ckpt_hash = hashlib.sha256(b"weights-only-ckpt").hexdigest()
    tok_hash = hashlib.sha256(b"config.json{}").hexdigest()
    patched = dict(priors)
    patched[prior] = dict(
        priors[prior],
        public_checkpoint_sha256=ckpt_hash,
        tokenizer_sha256=tok_hash,
    )
    monkeypatch.setattr(mango, "PRIORS", patched)

    run.check_weights("mango", prior, tmp_path)
    cfg_path = mango.configure(SETTINGS["mango"], prior, tmp_path, tmp_path, 0)
    cfg = yaml.safe_load(cfg_path.read_text())
    assert Path(cfg["model"]["prior_ckpt"]) == pub_ckpt
    assert Path(cfg["tokenizer"]["tokenizer_path"]) == pub_tok

    pub_ckpt.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="Unexpected SHA-256"):
        run.check_weights("mango", prior, tmp_path)


def test_priors_yaml_sha256_format():
    priors = yaml.safe_load((ROOT / "configs/priors.yaml").read_text())
    assert len(priors) == 18
    hex64 = re.compile(r"^[0-9a-f]{64}$")
    for name, entry in priors.items():
        for key in ("checkpoint_sha256", "public_checkpoint_sha256", "tokenizer_sha256"):
            if key in entry:
                assert hex64.fullmatch(str(entry[key])), (
                    f"{name}.{key} invalid SHA-256: {entry[key]}"
                )


def test_missing_mango_weights_clear_error(tmp_path):
    from benchmark import run

    with pytest.raises(FileNotFoundError, match="public Zenodo path"):
        run.check_weights("mango", "litr_prior_ablation_smiles_atomwise_75aug", tmp_path)
    with pytest.raises(FileNotFoundError, match="available on request"):
        run.check_weights("mango", "new_cumar_2M", tmp_path)
