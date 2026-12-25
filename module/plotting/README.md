# Benchmark and Profiling Figures

Run from the repository root with NumPy, pandas, and Matplotlib:

```bash
python -m benchmark_plot.benchmark --output ../NicheEnergy_results
```

| Output | Source table | Description |
|---|---|---|
| `Figure2.pdf` | [Benchmark scores](../metrics/README.md) | Mean $\pm$ SEM across valid technical runs per method and dataset, plus within-dataset min–max normalized `Total` score. |
| `FigureS1.pdf` | [Fig02_ablation_seed_axes.csv](../metrics/source_data/Fig02_ablation_seed_axes.csv) | MTG architectural ablation across three matched arms (full NicheEnergy, without Dirichlet energy, and DACA replaced by GATv2; 10 runs per arm, mean $\pm$ SD). |
| `FigureS2.pdf` | [sensitivity.csv](source_data/sensitivity.csv) | MTG hyperparameter sensitivity across 23 displayed configurations (5 runs per setting, mean $\pm$ SD). |
| `FigureS3.pdf` | [sensitivity.csv](source_data/sensitivity.csv) | STG hyperparameter sensitivity across 23 displayed configurations (3 runs per setting, mean $\pm$ SD). |
| `FigureS4.pdf` | [runtime.csv](source_data/runtime.csv) | Wall-clock runtime scaling across dataset sizes and method–dataset runtime heatmap. |
| `FigureS5.pdf` | [gpu_memory.csv](source_data/gpu_memory.csv) | Peak GPU process memory (GiB) across methods and datasets. |

Interactive per-dataset summaries and plots are also available in [benchmark_plot/](../../benchmark_plot/).

## Sensitivity ranges

The two figures show the same subset of one-at-a-time changes with the shared default at the right. The [full table](source_data/sensitivity_all.csv) includes the nine component scores, three averages and a display flag for each technical run. The 33 configurations per dataset comprise 29 original configurations and four additions (niche KL weight 0.05, 30 or 50 neighbors and Dirichlet weight 4). The original sweep already included a niche KL weight of 0.1.

The displayed range was revised after examining the original sweep. The plots omit the extreme niche KL weight of 0.5 and the 10-neighbor graph, and replace zero Dirichlet weight with 4. Supplementary Fig. 1 separately tests removal of Dirichlet regularization on MTG. For the candidate KL weights (0.05 and 0.1) and neighbor counts (30 and 50), the display rule was a decrease of at most 0.05 from the corresponding default mean on every axis in both datasets. This descriptive rule was applied after the original results were known. It does not establish equivalence. On STG, mean niche preservation fell from 0.543 at the default weight of 0.01 to 0.453 at 0.05 and 0.405 at 0.1. The plotted subset should not be used to infer stability over the entire sweep.
