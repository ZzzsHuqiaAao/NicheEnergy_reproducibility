# Figure 3 and Supplementary Figures S6–S20

Run `python -m analysis.spatial --output results` from the repository root. This command renders the figures from bundled coordinates, assignments and cell-wise Dirichlet energies. It recalculates the reported cortical scores before matching colors.

## Spatial maps

Fig. 3a and Supplementary Figs. S6–S8 show MTG UMAPs colored by cell type, batch and cortical layer. NicheEnergy, SIMVI and DECIPHER have separate intrinsic and niche projections. Single-embedding methods use their shared representation across columns.

For the human cortical maps, all 12 methods were clustered independently in each section with the same eligible cells and the same cluster count. K equals the number of distinct reference layers after excluding oENDO and oMURAL cells. The energy maps retain all cells. For Fig. 3c the ARI and arithmetic NMI printed below each map are means over ten runs on MTG section 3.

| Panel | Section | Layers | K | Cells in partitions | Cells in energy map |
|---|---|---|---:|---:|---:|
| Fig. 3b,c | MTG 3 | L1–L6 | 6 | 3,453 | 3,970 |
| Fig. S9 | MTG 1 | L1–L5 | 5 | 2,439 | 3,044 |
| Fig. S10 | MTG 2 | L4–L6 | 3 | 3,636 | 4,045 |
| Fig. S11 | STG 1 | L1–L6 | 6 | 5,437 | 6,135 |
| Fig. S12 | STG 2 | L1–L6 | 6 | 4,244 | 4,871 |
| Fig. S13 | STG 3 | L3–L6 | 4 | 3,504 | 3,918 |

- Figs. S14–S16 show the fine Allen CCF regions of mouse whole-brain sections 2.026, 2.037 and 2.040 (K = 66, 120 and 133).
- Fig. 3d and Figs. S17–S19 use CRC CODEX K = 9, fitted on 253,819 cells across 140 cores and scored on 9,595 cells in cores `4_8_B`, `9_17_B` and `18_36_A`.
- Fig. 3e and Fig. S20 use CosMx lymph node K = 4, fitted and scored on 19,718 cells.

## Source arrays and run coverage

- `raw` contains one displayed partition per method. `mapped` contains display indices matched to reference colors by maximum overlap after scoring. CRC uses full-cohort counts from `CRC_full_cohort_counts.csv`. Missing methods appear as N/A.
- In `MTG.npz` and `STG.npz`, `raw_by_run` is indexed by training run (0–9), method and cell. Filter by `section` and `evaluated` before scoring. A value of −1 denotes an excluded cell or an unavailable run. Cluster identifiers are local to each section.
- `cortical_runs.csv` lists all 720 section–method–run combinations. Of the 699 scored partitions, 609 use registered benchmark embeddings and 90 use additional STG outputs (`EXPLORATORY_ADDITIONAL`). STG SpiceMix had three valid runs per section, two training failures and five unregistered runs without usable output. The extra STG results are separate from Figure 2.
- `shown` identifies a shared run for all 12 maps within a section. Among registered runs available for all methods, the selected index maximizes the mean of NicheEnergy ARI and NMI. Only the maps use this selection. Fig. 3c averages all ten runs of each method.
- `energy_raw` stores per-cell energies across ten runs (three for CRC). Values are converted to within-section or within-core rank percentiles before averaging.
- `Figure3_all_method_metrics.csv` and `Figure3_cluster_display_numbers.csv` give the main-panel scores, cell counts and legend numbers. `spatial_runs.csv` lists the clustering settings used by the maps.

## Refitting a cortical partition

For a new representation, run the following command per training run. Use `--preset stg` for STG.

```bash
python -m module.analysis.niche_clustering --preset mtg_main \
  --metadata cells.csv --embeddings embedding.npz --output results/mtg
```

The CSV needs `cell_id`, `section`, `reference` (layer) and either `cluster_L1` (cell type) or a Boolean `fit` mask excluding oENDO and oMURAL. Use missing values for unannotated layers. Include `x` and `y` when requesting `--plot`. The NPZ must contain a numeric `s` matrix and matching `obs_names` in the same row order. The command fits Lloyd k-means with k-means++ initialization, 50 starts, at most 300 iterations, tolerance 0.0001 and clustering random state 20260903. It writes assignments for eligible cells and per-section K, ARI and NMI in `receipt.json`.
