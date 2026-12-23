# NicheEnergy_reproducibility

This repository contains the benchmarking workflows, biological analysis notebooks, and numerical source data accompanying the **NicheEnergy** study (companion software package: [NicheEnergy](https://github.com/ZzzsHuqiaAao/NicheEnergy)).

## Repository structure

- `analysis/`: interactive notebooks and panel scripts for spatial domain, tumor interface, persistent homology, niche-associated molecular expression, and colorectal cancer cohort analyses (Figures 3–6 and Supplementary Figures S6–S25).
- `benchmarking/`: training entry-point notebooks for NicheEnergy and baseline methods across the five benchmark datasets.
- `benchmark_metrics/`: benchmark metric evaluation notebooks (`scib-metrics` cell-type, niche, and batch-correction scores).
- `benchmark_plot/`: summary and plotting notebooks/scripts for quantitative benchmarks, ablations, hyperparameter sensitivity, runtime, and GPU memory (Figure 2 and Supplementary Figures S1–S5).
- `model/`: data preparation helpers, dataset configurations, three-stage protein training recipe, and comparator runners.
- `module/`: underlying analysis, scoring, and plotting modules together with bundled numerical source tables.

See [module/README.md](module/README.md) for instructions to reproduce all manuscript figures and statistical tables directly from the bundled source data.
