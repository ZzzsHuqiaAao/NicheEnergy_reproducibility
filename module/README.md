# Reproduce the figures

Run from the repository root. The plotting scripts use the bundled data.

```bash
conda env create -f module/analysis/environment.yml
conda activate nicheenergy-analysis
python -m module.plotting --output ../NicheEnergy_results
```

This command exports 28 PDFs (Figures 2–6 and Supplementary Figs. 1–23), Supplementary Table 1 (`TableS1.csv`), and supporting summary tables. To render a single figure group, pass `--group` (for example, `python -m module.plotting --group spatial --output ../NicheEnergy_results`).

## Figure index

| Figure | Group and script | Interactive notebooks and source data |
|---|---|---|
| Fig. 2 | [benchmark](../benchmark_plot/benchmark.py) | [Benchmark metrics](metrics/README.md) · [benchmark notebook](../benchmark_plot/benchmark.ipynb) |
| Fig. 3a–c | [spatial](../analysis/spatial.py) | [MTG](../analysis/merfish_mtg.ipynb) · intrinsic/niche UMAPs, Dirichlet energy, and cortical partitions |
| Fig. 3d,e | [spatial](../analysis/spatial.py) | [Spatial source data](analysis/source_data/spatial/README.md) · [CosMx](../analysis/cosmx.ipynb) |
| Fig. 4a–f | [xenium](../analysis/xenium_panels.py) | [Xenium](../analysis/xenium.ipynb) · cell types, malignant populations, tumor interfaces, and boundary metrics |
| Fig. 4g–j | [xenium](../analysis/xenium_panels.py) | [Xenium continued](../analysis/xenium_continued.ipynb) · Dirichlet energy, interface vs. core comparison, and persistent homology |
| Fig. 5a–d | [molecular](../analysis/molecular.py) | [CosMx](../analysis/cosmx.ipynb) · niche markers, cell-type composition, expression profiles, and *IFIT2* detection |
| Fig. 5e–g | [molecular](../analysis/molecular.py) | [Whole brain](../analysis/wholebrain.ipynb) · anatomical markers and *Thbs4* variation within telencephalic astrocytes |
| Fig. 6a–f | [crc](../analysis/crc_panels.py) | [CRC CODEX](../analysis/crc.ipynb) · representative cores, patient classification, composition, S1 abundance, paired neighbors, and proteins |
| Supplementary Figs. 1–5 | [benchmark](../benchmark_plot/benchmark.py) | [Ablation, MTG/STG parameter sensitivity, runtime, and GPU memory](plotting/README.md) |
| Supplementary Figs. 6–8 | [spatial](../analysis/spatial.py) | MTG multi-method intrinsic and niche UMAPs |
| Supplementary Figs. 9–13 | [spatial](../analysis/spatial.py) | MTG sections 1–2 and STG sections 1–3. MTG section 3 appears in Fig. 3c. |
| Supplementary Figs. 14–16 | [spatial](../analysis/spatial.py) | Mouse whole-brain sections 2.026, 2.037, and 2.040 |
| Supplementary Figs. 17–18 | [spatial](../analysis/spatial.py) | CRC CODEX cores `9_17_B` and `18_36_A` |
| Supplementary Figs. 19–21 | [xenium](../analysis/xenium_panels.py) | Section-1 malignant domains/interfaces, two-section UMAPs, and section-2 alpha-complex filtrations |
| Supplementary Fig. 22 | [molecular](../analysis/molecular.py) | Eight additional mouse whole-brain niche–marker pairs |
| Supplementary Fig. 23, Supplementary Table 1 | [crc](../analysis/crc_panels.py) | [34 tumor niche states and 10%–25% high-energy cutoff robustness](analysis/source_data/crc/figure6/README.md) |

## Training and scoring

For training new models from processed study inputs and scoring embeddings, see the [training notebooks](../benchmarking/), [dataset configurations](../model/benchmarking/configs/), [environment setup](../model/benchmarking/environments/README.md), [input specifications](../model/benchmarking/data/README.md), [comparator drivers](../model/benchmarking/comparators/README.md), and [scoring notebooks](../benchmark_metrics/). Full-cohort CRC CODEX protein training follows the three-stage procedure implemented in [model/crc.py](../model/crc.py) using the public `nicheenergy` package (`pip install nicheenergy`, Python 3.10) together with the protein likelihood and two-hop aligned context modules in `module/`.
