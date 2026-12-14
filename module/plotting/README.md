# Benchmark and Profiling Figures

Run from the repository root with NumPy, pandas, and Matplotlib:

```bash
python -m benchmark_plot.benchmark --output ../NicheEnergy_results
```

| Output | Source table | Description |
|---|---|---|
| `Figure2.pdf` | [Benchmark scores](../metrics/README.md) | Mean $\pm$ SEM across valid technical runs per method and dataset, plus within-dataset min–max normalized `Total` score. |
| `FigureS1.pdf` | [Fig02_ablation_seed_axes.csv](../metrics/source_data/Fig02_ablation_seed_axes.csv) | MTG architectural ablation across three matched arms (full NicheEnergy, without Dirichlet energy, and DACA replaced by GATv2; 10 runs per arm, mean $\pm$ SD). |
| `FigureS2.pdf` | [sensitivity.csv](source_data/sensitivity.csv) | MTG hyperparameter sensitivity across 23 parameter settings (5 runs per setting, mean $\pm$ SD). |
| `FigureS3.pdf` | [sensitivity.csv](source_data/sensitivity.csv) | STG hyperparameter sensitivity across 23 parameter settings (3 runs per setting, mean $\pm$ SD). |
| `FigureS4.pdf` | [runtime.csv](source_data/runtime.csv) | Wall-clock runtime scaling across dataset sizes and method–dataset runtime heatmap. |
| `FigureS5.pdf` | [gpu_memory.csv](source_data/gpu_memory.csv) | Peak GPU process memory (GiB) across methods and datasets. |

Interactive per-dataset summaries and plots are also available in [benchmark_plot/](../../benchmark_plot/).
