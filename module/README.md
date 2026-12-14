# Reproduce the figures

Run from the repository root. The bundled numerical source data allow reproducing all figures and statistical tables without downloading raw imaging/sequencing matrices or retraining neural networks on a GPU.

```bash
conda env create -f module/analysis/environment.yml
conda activate nicheenergy-analysis
python -m module.plotting --output ../NicheEnergy_results
```

This command exports 31 PDFs (Figures 2–6 and Supplementary Figures S1–S26), Supplementary Table S1 (`TableS1.csv`), and supporting summary tables. To render a single figure group, pass `--group` (for example, `python -m module.plotting --group spatial --output ../NicheEnergy_results`).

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
| Fig. 6a–g | [crc](../analysis/crc_panels.py) | [CRC CODEX](../analysis/crc.ipynb) · representative cores, patient classification, composition, S1 abundance, paired neighbors, and proteins |
| Fig. S1–S5 | [benchmark](../benchmark_plot/benchmark.py) | [Ablation, MTG/STG parameter sensitivity, runtime, and GPU memory](plotting/README.md) |
| Fig. S6–S8 | [spatial](../analysis/spatial.py) | MTG multi-method intrinsic and niche UMAPs |
| Fig. S9–S14 | [spatial](../analysis/spatial.py) | MTG and STG spatial partitions and cell-wise energy across replicates 1–3 |
| Fig. S15–S17 | [spatial](../analysis/spatial.py) | Mouse whole-brain sections 2.026, 2.037, and 2.040 |
| Fig. S18–S21 | [spatial](../analysis/spatial.py) | CRC CODEX cores `4_8_B`, `9_17_B`, `18_36_A` and CosMx human lymph node |
| Fig. S22–S24 | [xenium](../analysis/xenium_panels.py) | Section-1 malignant domains/interfaces, two-section UMAPs, and section-2 alpha-complex filtrations |
| Fig. S25 | [molecular](../analysis/molecular.py) | Eight additional mouse whole-brain niche–marker pairs |
| Fig. S26, Table S1 | [crc](../analysis/crc_panels.py) | [30 tumor niche states and 10%–25% high-energy cutoff robustness](analysis/source_data/crc/figure6/README.md) |

## What is recomputed

- **Benchmarks.** Component metrics (`NMI`, `ARI`, scaled `ASW`, `BRAS`, `kBET`, and graph connectivity) are verified against per-run axis scores across all 458 valid runs, and within-dataset min–max normalized `Total` scores are recomputed from method means.
- **Spatial domains and tumor interfaces.** Spatial scripts verify ARI and NMI scores on evaluated populations, apply Hungarian reference-color matching for display without modifying cluster assignments, compute within-section Dirichlet energy percentiles across runs, verify five-run malignant-cell clustering scores on both breast cancer Xenium sections, evaluate 15 paired interface-versus-core spatial blocks, and render lesion persistence diagrams. Optional alpha-complex filtration reconstruction from coordinates is available via `python -m module.analysis.xenium_topology --output ../NicheEnergy_checks` (`gudhi==3.11.0`).
- **Molecular analyses.** Detection rates, two-sided Fisher's exact tests for *IFIT2* across eight cell lineages (plus sensitivity analysis excluding interferon-stimulated cells), and within-subclass *Thbs4* comparisons are recomputed directly from measured transcript counts. Full transcriptome-wide marker screening from raw matrices is provided in [prepare_rna.py](analysis/prepare_rna.py) and [molecular_markers.py](analysis/molecular_markers.py).
- **CRC cohort analyses.** [crc_statistics.py](analysis/crc_statistics.py) refits 35-fold leave-one-patient-out classifiers across 10 runs and four per-core high-energy cutoffs (`10%, 15%, 20%, 25%`), refits the TrimNN comparator, evaluates the 25-type high-energy composition tests, and recomputes the 70-state patient-permutation screen alongside within-core paired neighbor (7 categories) and protein (54 markers) tests across 25 patients.

## Training and scoring

For training new models from processed study inputs and scoring embeddings, see the [training notebooks](../benchmarking/), [dataset configurations](../model/benchmarking/configs/), [environment setup](../model/benchmarking/environments/README.md), [input specifications](../model/benchmarking/data/README.md), [comparator drivers](../model/benchmarking/comparators/README.md), and [scoring notebooks](../benchmark_metrics/).

### NicheEnergy RNA configurations

| Dataset | Batch size | Spatial neighbors | Niche KL weight | Dirichlet weight |
|---|---:|---:|---:|---:|
| MTG, STG | 512 | 40 | 0.01 | 3.0 |
| Mouse whole brain | 500 | 40 | 0.10 | 2.0 |
| CosMx lymph node | 500 | 10 | 0.10 | 2.0 |

Full-cohort CRC CODEX protein training follows the three-stage procedure implemented in [model/crc.py](../model/crc.py) using the public `nicheenergy` package (`pip install nicheenergy`, Python 3.10) together with the protein likelihood and two-hop aligned context modules in `module/`.
