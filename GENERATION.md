# Running a generator

The published numbers come from the archived ledgers. The adapters here are a compact implementation of the corresponding recipes. They share the scoring functions, ledger and metrics. The [configuration](configs/models.yaml) fixes the optimization settings. The [task file](configs/tasks.yaml) specifies the targets, fingerprints and score transforms.

## Software and assets

Use a separate Linux environment for each generator. Run commands from this checkout. The benchmark reads the configuration files here, so install it in editable mode. A single visible GPU is sufficient. Checkpoint files must come from a trusted source.

| Generator | Upstream revision | Assets |
|---|---|---|
| [MANGO 1.0.0](https://github.com/LigandPro/MANGO/tree/ff0b80b961f1c2bb5519a76f4089dcadad47a263) | `ff0b80b961f1c2bb5519a76f4089dcadad47a263` | Recreate the paths in [priors.yaml](configs/priors.yaml) under the weights directory, including the tokenizer folder. |
| [ACEGEN 1.1](https://github.com/Acellera/acegen-open/tree/39394550394ad8550e9802111a7a68f55aab6095) | `39394550394ad8550e9802111a7a68f55aab6095` | `gru_chembl34` and its vocabulary from `acegen/priors/` in the pinned checkout. |
| [REINVENT4 4.7.15](https://github.com/MolecularAI/REINVENT4/tree/31b90474cabbebe4a37beb3f16e5b770ec602779) | `31b90474cabbebe4a37beb3f16e5b770ec602779` | `reinvent.prior` in the weights directory. |
| [DrugEx 3.4.8](https://github.com/CDDLeiden/DrugEx/tree/bf61ce71db96bdfe25cc2832ec0d4cf0b1142db4) | `bf61ce71db96bdfe25cc2832ec0d4cf0b1142db4` | `chembl_31_smiles_rnn_PT.pkg` and `chembl_31_smiles_rnn_PT.vocab` in the weights directory. |

MANGO weights are not distributed here. See [Weights and data](README.md#weights-and-data) to request a checkpoint and matching tokenizer. The runner checks asset hashes before training. Directory hashes cover relative paths and file contents in sorted path order. Do not add extra files to tokenizer directories.

### MANGO

~~~sh
python3.11 -m venv .venv-mango
source .venv-mango/bin/activate
python -m pip install -e '.[run]' 'mango-molecular-generator @ git+https://github.com/LigandPro/MANGO.git@ff0b80b961f1c2bb5519a76f4089dcadad47a263'
python -m benchmark.run --model mango --prior new_cumar_2M --weights weights \
    --task qed --seeds 0 --budget 200 --output outputs/smoke
~~~

The historical package was named `litr` (source snapshot `40b12ac146f2716572a21e35f571a6e0df87fa4e`). The runner uses the public MANGO training API. Both versions use the REINVENT squared error with the sampled KL term, entropy term and an additional half-weighted mean replay loss. The buffer retains up to 1,000 high-scoring canonical molecules. New entries must meet the valid batch's 80th percentile. Up to 16 are sampled uniformly every ten updates, starting with the first. The released API and dependency versions differ from the archived environment. Exact seed-by-seed regeneration on GPU has not been verified.

### External models

Install each generator from a clean checkout of the revision in the table. ACEGEN uses the unmodified upstream package. In a fresh Python 3.11 environment, run the following commands.

~~~sh
git clone https://github.com/Acellera/acegen-open.git ../acegen-open
git -C ../acegen-open switch --detach 39394550394ad8550e9802111a7a68f55aab6095
python -m pip install -e ../acegen-open -e '.[run]'
~~~

For the other two packages apply the runtime changes below before installing each checkout with the corresponding upstream instructions. In each generator environment, also install this benchmark with `python -m pip install -e '.[run]'`.

~~~sh
git -C ../REINVENT4 apply "$PWD/patches/reinvent.patch"
git -C ../DrugEx apply "$PWD/patches/drugex.patch"
~~~

The patches cover REINVENT component caching and metadata, and DrugEx single-worker and device handling. Upstream license files accompany each patch. The REINVENT4 process runs the staged-learning CLI and sends batches to a separate scorer through stdin. DrugEx submits policy and best-state samples to the same oracle.

REINVENT4 4.7.15 resolves the seed as `args.seed or config.seed`. The historical launcher supplied only `--seed`. All 25 logs for replicate 0 show `--seed 0` without the seed initialization message, whereas all 25 for replicate 1 record initialization. New runs set the seed in TOML, including zero. Keep reruns separate from the archived scores.

The ACEGEN adapter uses ACEGEN's GRU and sampling utilities with the benchmark's augmented-likelihood update and prioritized replay. The archived configuration requested length 100. The wrapper omitted that argument when constructing `TokenEnv`, so the effective environment limit was 200. This adapter sets 200 explicitly. The setting differs from the value 100 in the local manuscript's supplementary optimization table.

The following are observed versions in the audited environments, provided to help resolve upstream installations.

| Environment | Python | PyTorch | NumPy | Other packages |
|---|---|---|---|---|
| Historical MANGO | 3.11 | 2.11.0 | 2.4.4 | Lightning 2.6.1, Transformers 4.57.6 |
| ACEGEN | 3.11 | 2.11.0 | 2.4.4 | TorchRL 0.11.1, TensorDict 0.11.0, Transformers 4.24.0 |
| DrugEx | 3.11 | 2.11.0 | 2.4.4 | pandas 3.0.2 |
| REINVENT4 | 3.11 | 2.9.1 | 1.26.4 | pandas 3.0.2 |

These environments used RDKit 2026.03.1. For the public MANGO revision use its declared PyTorch range.

### QSAR worker

Run DRD2, GSK3B and JNK3 through an isolated Python 3.10 environment. The archived setup used PyTDC 1.1.15, scikit-learn 1.2.2, RDKit 2023.09.6, NumPy 1.26.4, SciPy 1.15.3 and pandas 2.3.3. Set the following in each generator shell, using your actual interpreter path.

~~~sh
export TDC_PYTHON="$HOME/.venvs/tdc/bin/python"
export TDC_CACHE_DIR="$HOME/tdc_oracle_cache"
~~~

Place the trusted PyTDC model files under `$TDC_CACHE_DIR/<name>/oracle/<name>_current.pkl`, using lowercase names `drd2`, `gsk3b` and `jnk3`. [The worker](benchmark/tdc_worker.py) verifies SHA-256 before loading a model. A changed asset requires a separate evaluation.

## Full evaluation

Run each command in the corresponding environment after setting up its assets.

~~~sh
python -m benchmark.run --model mango --prior new_cumar_2M --suite paper
python -m benchmark.run --model acegen --suite paper
python -m benchmark.run --model reinvent4 --suite paper
python -m benchmark.run --model drugex --suite paper
~~~

Use `--suite full` for the original 25 tasks or `--task qsar_jnk3 --seeds 0 1` for two individual runs. All five seeds run by default. Each cell has its own process and directory under `outputs/<task>/<model>/seed_NNN/`. Each directory holds `config.json`, `oracle_ledger.csv` with call index, canonical SMILES and score, and `metrics.json` on success. Existing directories block overwrites. Use a fresh `--output` directory for a new attempt. Short smoke budgets are for testing only.

Keep smoke runs outside the suite directory. To summarize five seeds, select the same panel used for generation:

~~~sh
python -m scripts.reproduce_results --from-runs outputs --suite paper
~~~

Use `--suite full` to require all 25 tasks. Collect with the same checkout used for generation: `recipe_sha256` covers the local benchmark modules, YAML files and patches, not installed dependencies. The collector verifies run identities and the hashes of `config.json` and `oracle_ledger.csv` recorded in `metrics.json`. It recalculates metrics from each ledger and writes `outputs/rerun/{runs,summary}.csv`. Missing cells fail the check.

## Audit an original export

The data source was the ordered set of charged, valid records in each historical `oracle_ledger.csv`. The original ledgers contain canonical SMILES and additional audit fields. The compact runner writes only paid queries. To regenerate one NPZ from the original source files, run the command below.

~~~sh
python -m scripts.export_ledger new_cumar_2M /path/to/original/suite
~~~

The exporter verifies every ledger against [runs.csv](results/runs.csv), checks distinct canonical keys and contiguous query indices, and writes `outputs/export/new_cumar_2M.npz`. Compare the arrays by key, since ZIP compression can differ between library versions. The manuscript plotting inputs were checked against source revision `2c45f425f0d8c2d2137990faad27d7481cc4b0cc`. The release manifest distinguishes hashes recorded at run time from weight hashes obtained later (`assets_at_audit`).
