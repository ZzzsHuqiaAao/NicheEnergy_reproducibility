# NicheEnergy_reproducibility

This repository contains the benchmarking workflows, biological analysis notebooks, and numerical source data accompanying the **NicheEnergy** study (companion software package: [NicheEnergy](https://github.com/ZzzsHuqiaAao/NicheEnergy)).

[Prepare the five benchmark datasets and Xenium from public files](model/benchmarking/data/README.md).

## Repository structure

- `analysis/`: interactive notebooks and panel scripts for spatial domain, tumor interface, persistent homology, niche-associated molecular expression, and colorectal cancer cohort analyses (Figures 3–6 and Supplementary Figs. 6–23).
- `benchmarking/`: training entry-point notebooks for NicheEnergy and baseline methods across the five benchmark datasets.
- `benchmark_metrics/`: benchmark metric evaluation notebooks (`scib-metrics` cell-type, niche, and batch-correction scores).
- `benchmark_plot/`: summary and plotting notebooks/scripts for quantitative benchmarks, ablations, hyperparameter sensitivity, runtime, and GPU memory (Figure 2 and Supplementary Figs. 1–5).
- `model/`: data preparation helpers, dataset configurations, three-stage protein training recipe, and comparator runners.
- `module/`: underlying analysis, scoring, and plotting modules together with bundled numerical source tables.

See [module/README.md](module/README.md) for instructions to reproduce Figures 2–6, Supplementary Figures 1–23 and Supplementary Table 1 from the bundled data.
