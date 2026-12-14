# Figure 3 and Supplementary Figures S6–S21

Run `python -m analysis.spatial --output results` from the repository root to regenerate Figure 3 and Supplementary Figures S6–S21 from the bundled coordinates, cluster assignments, and cell-wise Dirichlet energy arrays.

## Panels and clustering summary

- **Fig. 3a and Supplementary Figs. S6–S8**: intrinsic (`z`) and niche (`s`) UMAP projections on human MERFISH MTG colored by cell type, batch, and cortical layer. NicheEnergy, SIMVI, and DECIPHER display disentangled intrinsic and niche projections; single-embedding methods use their unified representation across columns.
- **Fig. 3b–e and Supplementary Figs. S9–S21**: spatial domain partitions and multi-run cell-wise Dirichlet energy percentile maps across all five benchmark datasets under a shared clustering protocol per dataset.

| Panels | Dataset and clustering protocol | Energy runs |
|---|---|---|
| Fig. 3b,c and Fig. S9–S11 | Human MERFISH MTG (`K = 5`; fitted and scored on 9,528 layer-eligible cells, projected onto all 11,059 cells across 3 sections) | 10 runs |
| Fig. S12–S14 | Human MERFISH STG (`K = 7`; fitted on 14,924 cells across 3 sections, color-matched on 13,185 layer-eligible cells) | 10 runs |
| Fig. S15–S17 | Mouse whole-brain MERFISH (`K = 66, 120, 133` on fine Allen CCF regions in sections `2.026`, `2.037`, and `2.040`) | 10 runs |
| Fig. 3d and Fig. S18–S20 | Human CRC CODEX (`K = 9`; fitted on all 253,819 cells across 140 cores, scored on 9,595 cells across representative cores `4_8_B`, `9_17_B`, and `18_36_A`) | 3 runs |
| Fig. 3e and Fig. S21 | Human lymph node CosMx (`K = 4`; fitted and scored on all 19,718 cells) | 10 runs |

## Source arrays

- `raw` stores cluster assignments per method and cell; ARI and arithmetic NMI are computed directly on `raw` over `evaluated` cells before any display color matching.
- `mapped` stores display color indices obtained via Hungarian linear assignment maximizing overlap with reference annotations (`CRC_full_cohort_counts.csv` provides full-cohort contingency counts for CRC). Missing comparator entries are shown as `N/A`.
- `energy_raw` stores per-cell weighted Dirichlet energies across runs (`energy_run`); values are converted to within-section (or within-core) rank percentiles and averaged across runs.
- `Figure3_all_method_metrics.csv` and `Figure3_cluster_display_numbers.csv` record the verified ARI/NMI values, evaluated denominators, and reference-matched legend numbering.
