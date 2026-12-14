import json

import pytest
import yaml

from benchmark import results
from benchmark.metrics import metrics
from benchmark.results import (
    FIGURE,
    PAPER,
    RESULTS,
    ROOT,
    SETTINGS,
    TASKS,
    load_runs,
    output_path,
    recipe_sha256,
    sha256,
    summarize,
    validate,
)
from scripts.export_ledger import charged_scores, find_ledger
from scripts.reproduce_results import collect, verify_release


def test_archived_ledger(tmp_path):
    path = tmp_path / "oracle_ledger.csv"
    path.write_text(
        "unique_call_index,canonical_smiles,validity_flag,charged,final_score\n"
        "2,CO,True,True,0.3\n1,C,True,True,0.2\n,,False,False,0.0\n"
    )
    assert charged_scores(path).tolist() == [0.2, 0.3]
    with path.open("a") as f:
        f.write("3,C,True,True,0.5\n")
    with pytest.raises(ValueError, match="index 3"):
        charged_scores(path)


def test_find_ledger_by_content(tmp_path):
    for model in ("other", "renamed"):
        path = tmp_path / model / "seed_000" / "oracle_ledger.csv"
        path.parent.mkdir(parents=True)
        path.write_text(model)
    digest = sha256(path)
    assert find_ledger(tmp_path, 0, digest) == path
    with pytest.raises(ValueError, match="No matching ledger"):
        find_ledger(tmp_path, 1, digest)
    path.write_text("changed")
    with pytest.raises(ValueError, match="No matching ledger"):
        find_ledger(tmp_path, 0, digest)


def test_coverage():
    rows = load_runs()
    priors = yaml.safe_load((ROOT / "configs/priors.yaml").read_text())
    models = priors.keys() | set(FIGURE.values())
    assert (len(models), len(TASKS), len(PAPER), len(rows)) == (21, 25, 24, 2625)
    validate(rows, models)
    with pytest.raises(ValueError, match="1 missing"):
        validate(rows[:-1], models)
    with pytest.raises(ValueError, match="1 duplicate"):
        validate([*rows, rows[0]], models)
    assert sum(r["calls"] < 10000 and r["task"] in PAPER for r in rows) == 56


@pytest.mark.parametrize("seed", ["0", 0.1, False])
def test_invalid_seed_cannot_disappear_from_a_sum(seed):
    rows = load_runs()
    rows[0]["seed"] = seed
    with pytest.raises(ValueError, match="integer seed"):
        summarize(rows)


def test_paper_values():
    # Independent transcription of ChemRxiv v1, sections 2.3.1 to 2.3.3.
    expected = {
        "new_cumar_2M": (14.648, 0.110, 16.629),
        "new_cumar_10M": (14.189, 0.168, 16.131),
        "new_cumar_50M": (14.564, 0.108, 16.580),
        "acegen_gru": (14.626, 0.025, 17.264),
        "reinvent4_replay": (14.351, 0.174, 17.436),
        "drugex_lstm_chembl31_native_batching": (13.592, 0.175, 15.353),
        "litr_prior_ablation_smiles_atomwise_0aug": (13.501, 0.079, 15.110),
        "litr_prior_ablation_smiles_atomwise_75aug": (13.834, 0.084, 15.599),
        "litr_prior_ablation_smiles_atomwise_100aug": (13.993, 0.104, 15.775),
    }
    paper = {r["model"]: r for r in summarize(load_runs()) if r["tasks"] == 24}
    for model, target in expected.items():
        row = paper[model]
        assert (
            tuple(round(row[k], 3) for k in ("sum_auc10_mean", "sum_auc10_sd", "sum_top10_mean"))
            == target
        ), model


def test_recompute_entire_release():
    rows, summary = verify_release(summary_only=False)
    assert (len(rows), len(summary)) == (2625, 42)


def test_incomplete_manifest(tmp_path, monkeypatch):
    manifest = json.loads((RESULTS / "manifest.json").read_text())
    del manifest["sha256"]["runs.csv"]
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(results, "RESULTS", tmp_path)
    with pytest.raises(ValueError, match="checksums"):
        load_runs()


def test_paper_ablations():
    from statistics import mean

    rows = load_runs()
    prefix = "litr_prior_ablation_"
    smiles = prefix + "smiles_atomwise_75aug"
    auc = {r["model"]: r["sum_auc10_mean"] for r in summarize(rows) if r["tasks"] == 24}
    effects = {
        "smiles": 0.067,
        "selfies": 0.103,
        "ais": -0.212,
        "deepsmiles": -0.224,
        "safe": -0.058,
    }
    for representation, effect in effects.items():
        atom = smiles if representation == "smiles" else prefix + representation + "_atomwise"
        assert round(auc[prefix + representation + "_bpe"] - auc[atom], 3) == effect

    def change(model, task):
        def task_mean(name):
            return mean(r["auc10"] for r in rows if r["model"] == name and r["task"] == task)

        return round(task_mean(model) - task_mean(smiles), 3)

    assert change(prefix + "smiles_bpe", "guacamol_albuterol_similarity") == 0.032
    assert change(prefix + "smiles_bpe", "guacamol_isomers_c11h24") == -0.053
    assert change("new_cumar_2M", "guacamol_isomers_c11h24") == 0.524
    assert change("new_cumar_2M", "guacamol_deco_hop") == -0.155


def test_collect_new_paper_run(tmp_path):
    recipe = recipe_sha256()
    for task in PAPER:
        for seed in range(5):
            folder = tmp_path / task / "new_cumar_2M" / f"seed_{seed:03d}"
            folder.mkdir(parents=True)
            config = {
                "model": "mango",
                "prior": "new_cumar_2M",
                "seed": seed,
                "task": task,
                "budget": 10000,
                "settings": SETTINGS["mango"],
                "recipe_sha256": recipe,
            }
            (folder / "config.json").write_text(json.dumps(config))
            ledger = folder / "oracle_ledger.csv"
            ledger.write_text("call,smiles,score\n1,CCO,0.0\n")
            stats = {
                **metrics([0.0]),
                "ledger_sha256": sha256(ledger),
                "config_sha256": sha256(folder / "config.json"),
            }
            (folder / "metrics.json").write_text(json.dumps(stats))
    rows, summary = collect(tmp_path, suite="paper")
    assert len(rows) == 120 and len(summary) == 1 and summary[0]["complete"] == 0
    with pytest.raises(ValueError, match="5 missing"):
        collect(tmp_path, suite="full")
    for field, value, message in [
        ("seed", 0, "identity"),
        ("task", "other", "identity"),
        ("model", "acegen", "generator"),
        ("settings", {}, "settings"),
        ("recipe_sha256", "stale", "recipe"),
        ("extra", "changed", "config_sha256"),
    ]:
        (folder / "config.json").write_text(json.dumps({**config, field: value}))
        with pytest.raises(ValueError, match=message):
            collect(tmp_path, suite="paper")
    (folder / "config.json").write_text(json.dumps(config))
    ledger.write_text("call,smiles,score\n1,CC,0.0\n")
    with pytest.raises(ValueError, match="ledger_sha256"):
        collect(tmp_path, suite="paper")
    ledger.write_text("call,smiles,score\n1,CCO,0.0\n2,CCO,0.0\n")
    with pytest.raises(ValueError, match="Invalid query"):
        collect(tmp_path, suite="paper")


def test_archive_is_not_an_output_directory(tmp_path):
    link = tmp_path / "export"
    link.symlink_to(RESULTS / "trajectories", target_is_directory=True)
    with pytest.raises(ValueError, match="outside"):
        output_path(link / "new_cumar_2M.npz")
