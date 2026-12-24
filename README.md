<div align="center">

# MANGO-benchmark

**Goal-directed molecular generation benchmark for MANGO**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-2ea44f?style=flat-square)](LICENSE)
[![Preprint: ChemRxiv](https://img.shields.io/badge/preprint-ChemRxiv-b31b1b?style=flat-square)](https://doi.org/10.26434/chemrxiv.15013432/v1)
[![Weights: Zenodo](https://img.shields.io/badge/weights-Zenodo-024DAD?style=flat-square)](https://doi.org/10.5281/zenodo.25414407)
[![LigandPro](https://img.shields.io/badge/org-LigandPro-1f6feb?style=flat-square)](https://ligandpro.ru/en)

[Run the benchmark](#run-the-benchmark) · [CPU reproduction](#reproduce-the-paper-on-cpu) · [Figure 3](#figure-3) · [Data format](#what-the-data-contain) · [Citation](#citation)

</div>

---

Reproduce the RL results of [Gurevich et al., MANGO, ChemRxiv v1](https://doi.org/10.26434/chemrxiv.15013432/v1), sections 2.3.1–2.3.3 and 4.5. This repository covers Figure 3 and Supplementary Figures S4 and S5. Distribution learning and the separate scaffold-decoration study use different evaluations.

```mermaid
flowchart LR
    G["Generators<br/>MANGO · ACEGEN<br/>REINVENT4 · DrugEx"] --> O["Shared Oracle & Ledger<br/>canonical isomeric SMILES<br/>10,000 distinct queries"]
    O --> T["Archived Trajectories<br/>21 NPZ files · 2,625 runs"]
    T --> M["Trapezoidal Metrics<br/>AUC Top-10 & Terminal Top-10"]
    M --> R["Summary & Figures<br/>24-task paper · 25-task audit"]
```

## Run the benchmark

To **run a generator**, start in the repository root with one CUDA GPU. Follow the [installation and weights guide](GENERATION.md#software-and-assets) for your generator. To **recompute existing scores** without a GPU or weights, skip to [CPU reproduction](#reproduce-the-paper-on-cpu).

First, run a small MANGO check on QED using a public Zenodo prior (after extracting `mango_zenodo_tier1.zip` into `weights/`). This task does not require PyTDC.

```sh
python -m benchmark.run --model mango --prior litr_prior_ablation_smiles_atomwise_75aug \
    --weights weights --task qed --seeds 0 --budget 200 --output outputs/smoke
```

Check `outputs/smoke/qed/litr_prior_ablation_smiles_atomwise_75aug/seed_000/metrics.json` for `calls` and `budget_reached`. Keep this check separate from the paper results.

Next, configure the [QSAR worker](GENERATION.md#qsar-worker), then run and summarize the paper panel (24 tasks × seeds 0–4, up to 10,000 distinct queries per run):

```sh
python -m benchmark.run --model mango --prior litr_prior_ablation_smiles_atomwise_75aug \
    --weights weights --suite paper --output outputs/paper
python -m scripts.reproduce_results --from-runs outputs/paper --suite paper \
    --output outputs/report
```

This command runs the open-benchmark GuacaMol prior included in the Zenodo archive; to run the CuMAr 2M headline model from [Figure 3](#figure-3), replace `--prior litr_prior_ablation_smiles_atomwise_75aug` with `--prior new_cumar_2M` after requesting the CuMAr weights (see [Weights and data](#weights-and-data)). Compare `sum_auc10_mean` and `sum_top10_mean` in `outputs/report/summary.csv` with [results/summary.csv](results/summary.csv) and [Figure 3](#figure-3). Higher is better. For the 25-task audit including Valsartan SMARTS, use `--suite full` in both commands and a fresh output directory.

[Run ACEGEN, REINVENT4 or DrugEx](GENERATION.md#full-evaluation) · [Benchmark your own generator](GENERATION.md#benchmark-your-own-generator)

## Reproduce the paper on CPU

Run from the root of this checkout with Python 3.11. No model weights, GPU, network access after installation or cluster scheduler are needed for the analysis.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m scripts.reproduce_results
```

The command checks the archived data, integrates 2,625 score trajectories and compares every run and both panel summaries with the released CSVs. It writes new CSVs to `outputs/reproduced/`. Use `--summary-only` for a quick check from the run table.

```sh
python -m pip install -e '.[plots,dev,run]'
python -m scripts.figures
python -m pytest -q
```

Plotting requires Arial regular and bold. The script writes PDF, SVG and PNG files to `outputs/figures/`. See [Generation](GENERATION.md) to rerun a generator or recover the original trajectory export.

## Figure 3

Each entry is a sum over 24 tasks, averaged over five replicates. The uncertainty is the sample standard deviation of the five sums. We selected CuMAr 2M retrospectively by mean AUC on this panel.

| Generator | Sum of PMO AUC Top-10 | Sum of terminal Top-10 | Runs reaching 10,000 |
|---|---:|---:|---:|
| MANGO, CuMAr 2M | 14.648 ± 0.110 | 16.629 | 106/120 |
| ACEGEN | 14.626 ± 0.025 | 17.264 | 120/120 |
| REINVENT4 | 14.351 ± 0.174 | 17.436 | 115/120 |
| DrugEx | 13.592 ± 0.175 | 15.353 | 120/120 |

For the archived REINVENT4 runs, `seed=0` is a replicate label, not a fixed random seed. The scores can be recomputed from the archive, but a new run with seed zero need not reproduce those molecules. See [Generation](GENERATION.md) for the seed fix and ACEGEN's effective sequence length.

## What the data contain

- [runs.csv](results/runs.csv) has one row per model, task and seed. `calls` counts distinct valid queries. `auc10` and `top10` are the two paper endpoints. The additional Top-1 and Top-100 columns use the same trajectories.
- [summary.csv](results/summary.csv) contains two panels. Select `tasks=24` for the paper. The 25-task panel retains Valsartan SMARTS for audit. The release includes 15 GuacaMol priors, three CuMAr priors and three external generators. The GuacaMol SMILES atomwise 75% prior occurs in both ablations and is stored once.
- [trajectories/](results/trajectories/) contains one compressed NumPy archive per model. Each array contains the original scores in paid query order, with no padding. These files support recomputing the metrics. Rechecking canonicalization or model outputs requires the original molecular records.
- [manifest.json](results/manifest.json) lists the evaluation protocol, model IDs, software versions for reruns and SHA-256 checksums for the release files and external weights and vocabularies. MANGO checkpoint and tokenizer checksums are in [priors.yaml](configs/priors.yaml).

```python
import numpy as np
from benchmark.metrics import metrics

with np.load("results/trajectories/new_cumar_2M.npz", allow_pickle=False) as archive:
    print(metrics(archive["qsar_jnk3/0"]))
```

## Scoring and aggregation

Each (model, task, seed) starts with an empty ledger. The first valid submission of a canonical isomeric SMILES consumes one query, including submissions for checkpoint selection. Repeats reuse the score. An invalid molecule consumes no query. After 10,000 distinct evaluations the adapter stops before any update with a partial reward vector.

[metrics.py](benchmark/metrics.py) integrates the running mean of the best ten distinct molecules by trapezoids, starting at zero and sampling every 100 queries. The final partial interval closes at the last observed query. If a native run ends early, v1 carries the final value forward to 10,000 for integration only. The normalized area divides by 10,000. The terminal metric uses the observed final set. A dagger in Figure 3 marks a model–task pair with at least one short seed.

[results.py](benchmark/results.py) requires exactly one run for each expected cell. It sums tasks within each seed before computing means and sample standard deviations. The published 24-task panel contains 2,520 runs, including 56 short runs.

## Weights and data

This repository contains score trajectories, not model weights or training datasets. Weights-only open-benchmark MANGO priors (15 GuacaMol seed-42 priors and 3 MOSES priors) and all 10 matching ChEMBL 33 tokenizers are publicly available on Zenodo at [https://doi.org/10.5281/zenodo.25414407](https://doi.org/10.5281/zenodo.25414407) (`mango_zenodo_tier1.zip`, CC BY-SA 4.0). Extracting that archive directly into `weights/` is supported out of the box by `benchmark.run` for all 15 `litr_prior_ablation_*` priors, with SHA-256 verification against both the original full checkpoints and the public weights-only exports in [priors.yaml](configs/priors.yaml).

To request CuMAr-trained priors (2M, 10M, 50M), curated CuMAr datasets, or the original full checkpoints (including optimizer state), contact [Pavel Gurevich](mailto:p.gurevich@ligandpro.ru) and specify the prior, representation and tokenizer. Access to CuMAr data and CuMAr-trained weights is subject to the underlying sources' licensing and redistribution terms. See [MANGO's access instructions](https://github.com/LigandPro/MANGO#model-weights-and-data) and the [preprint](https://doi.org/10.26434/chemrxiv.15013432/v1), Data availability.

## Citation

If you use this benchmark or the archived trajectories in your work, please cite the MANGO preprint (see also [CITATION.cff](CITATION.cff)):

```bibtex
@article{gurevich2026mango,
  title   = {MANGO: A Modular Autoregressive Transformer for Molecular Generation and Optimization},
  author  = {Gurevich, Pavel E. and Kholmanskikh, Daniil D. and Schneider, Mark Yu. and Ryabchenko, Daria A. and Fedisheva, Kseniia A. and Kadyrov, Shamil D. and Oseledets, Ivan V. and Nikolenko, Sergei A. and Pak, Marina A.},
  journal = {ChemRxiv},
  year    = {2026},
  doi     = {10.26434/chemrxiv.15013432/v1},
  url     = {https://doi.org/10.26434/chemrxiv.15013432/v1}
}
```

## License and links

The benchmark code is released under the [MIT License](LICENSE), like [MANGO](https://github.com/LigandPro/MANGO/blob/main/LICENSE). Third-party code and patches retain their upstream licenses; see [NOTICE](NOTICE) and [patches/](patches/). Pretrained weights and proprietary training data are outside this release.

Please cite [the preprint](https://doi.org/10.26434/chemrxiv.15013432/v1) and the relevant generator and benchmark papers cited there.

- **Code & data**: [MANGO](https://github.com/LigandPro/MANGO) · [CuMAr](https://github.com/LigandPro/CuMAr) · [MANGO-benchmark](https://github.com/LigandPro/MANGO-benchmark)
- **Organization**: [LigandPro](https://ligandpro.ru/en) · [GitHub](https://github.com/LigandPro)
