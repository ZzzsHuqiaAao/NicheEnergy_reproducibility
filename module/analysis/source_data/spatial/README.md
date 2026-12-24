# Figure 3 and Supplementary Figs. 6–18

Run `python -m analysis.spatial --output results` from the repository root. This command renders the figures from bundled coordinates, assignments and cell-wise Dirichlet energies. It recalculates the reported cortical scores before matching colors.

| Panel | Section | Layers | K | Cells in partitions | Cells in energy map |
|---|---|---|---:|---:|---:|
| Fig. 3b,c | MTG 3 | L1–L6 | 6 | 3,453 | 3,970 |
| Supplementary Fig. 9 | MTG 1 | L1–L5 | 5 | 2,439 | 3,044 |
| Supplementary Fig. 10 | MTG 2 | L4–L6 | 3 | 3,636 | 4,045 |
| Supplementary Fig. 11 | STG 1 | L1–L6 | 6 | 5,437 | 6,135 |
| Supplementary Fig. 12 | STG 2 | L1–L6 | 6 | 4,244 | 4,871 |
| Supplementary Fig. 13 | STG 3 | L3–L6 | 4 | 3,504 | 3,918 |

- Supplementary Figs. 14–16 show the fine Allen CCF regions of mouse whole-brain sections 2.026, 2.037 and 2.040 (K = 66, 120 and 133).
- Fig. 3d and Supplementary Figs. 17–18 use CRC CODEX K = 9, fitted on 253,819 cells across 140 cores and scored on 9,595 cells in cores `4_8_B`, `9_17_B` and `18_36_A`.
- Fig. 3e uses CosMx lymph node K = 4, fitted and scored on 19,718 cells.

## Source arrays and run coverage

- `raw` contains one displayed partition per method. `mapped` contains display indices matched to reference colors by maximum overlap after scoring. CRC uses full-cohort counts from `CRC_full_cohort_counts.csv`. Missing methods appear as N/A.
- In `MTG.npz` and `STG.npz`, `raw_by_run` is indexed by training run (0–9), method and cell. Filter by `section` and `evaluated` before scoring. A value of −1 denotes an excluded cell or an unavailable run. Cluster identifiers are local to each section.
- `cortical_runs.csv` contains the 609 reported section-level partitions. The `shown` column marks the shared run with the highest mean of NicheEnergy ARI and NMI among runs available for all 12 methods.
- `energy_raw` stores per-cell energies across ten runs (three for CRC). Values are converted to within-section or within-core rank percentiles before averaging.
- `Figure3_all_method_metrics.csv` and `Figure3_cluster_display_numbers.csv` give the main-panel scores, cell counts and legend numbers. `spatial_runs.csv` lists the clustering settings used by the maps.

## Refitting a cortical partition

For a new representation, run the following command per training run. Use `--preset stg` for STG.

```bash
python -m module.analysis.niche_clustering --preset mtg_main \
  --metadata cells.csv --embeddings embedding.npz --output results/mtg
```

The CSV needs `cell_id`, `section`, `reference` (layer) and either `cluster_L1` (cell type) or a Boolean `fit` mask excluding oENDO and oMURAL. Use missing values for unannotated layers. Include `x` and `y` when requesting `--plot`. The NPZ must contain a numeric `s` matrix and matching `obs_names` in the same row order.
