# CRC CODEX cohort analyses

## Reproduce Figure 6, Supplementary Figure 25 and Table S1

Run these commands from the repository root in the [analysis environment](../../../environment.yml).

```bash
python -m analysis.crc_panels --output results
python -m module.analysis.replay_published --output results/paired_checks
```

The first command writes `Figure6.pdf`, `FigureS25.pdf`, `TableS1.csv` and detailed tables in `results/crc/`. It uses the bundled cell assignments, core summaries, patient predictions and reference tables. The second command independently checks the 34 state, seven neighborhood and 54 protein tests from the patient summaries. See the [executed CRC notebook](../../../../../analysis/crc.ipynb) for individual panels.

## Patient classification and composition

- **Figure 6a.** The two examples are the eligible CLR and DII cores closest to their respective patient-balanced group centroids by mean squared Hellinger distance across broad cell-type and neighborhood compositions. In `all_core_selection.csv`, `n_cells` counts all cells and `n_frozen_anchors` counts tumor cells retained for state inference.
- **Figure 6b.** All 140 cores from 35 patients (17 CLR, 18 DII) enter the classification analysis. For each run, we select the top 20% of cells per core by weighted Dirichlet energy using 30 neighbors. We calculate 25 cell-type fractions per core after annotation filtering and average each patient's four core fractions with equal weights. The dashed NicheEnergy curve is the pointwise mean of ten leave-one-patient-out ROC curves. Its area equals the mean of the ten AUROCs. Solid curves show TrimNN and functional CN. Intervals for run-specific AUROCs use 5,000 stratified patient-bootstrap draws.
- **Figure 6c.** We average patient fractions over runs 0–2 before two-sided Mann–Whitney tests. The panel shows the five populations with nominal `p < 0.05`. `c_group_tests.csv` reports all 25 tests and their Benjamini–Hochberg (BH) adjustments. `c_neighborhood_difference_components.csv` gives the contributions from the nine reference cellular neighborhoods.
- **Table S1.** `sensitivity_summary.csv` and the other `sensitivity_*.csv` files record classification and composition analyses across the 10%, 15%, 20% and 25% cutoffs.

To refit the functional CN outer folds with `glmnet`, run `Rscript module/analysis/crc_cn.R results/crc`. To recompute the energy ranks with full-cohort embeddings, run `python -m module.analysis.crc_ranks --embeddings seed{0..9}.npz --verify --output results/ranks`.

## Tumor niche states

- **Figure 6d and Supplementary Figure 25.** The 129 cores with at least 20 tumor cells contribute all 46,777 tumor cells, regardless of energy. `d_inclusion.csv` records the counts in all 140 cores. `d_tumor_cells.csv.gz` contains the consensus assignments. We average 15-neighbor connectivity matrices in the niche representation across runs 0–2 and apply Leiden clustering at resolution 0.25. We rank states by cell count. S1 contains 7,864 cells across all 35 patients.
- **Abundance.** `core_state_counts.csv`, `core_state_fractions.csv` and `patient_state_fractions.csv` preserve the aggregation from cells to patients. Each patient contributes the mean of their eligible core fractions, including zeros. The [state screen](../state_abundance_screen.csv) contains two-sided patient-label permutation tests with 10,000 draws and BH correction across all 34 states. `mean0` and `mean1` are the CLR and DII means. `effect` gives DII minus CLR as a fraction. Supplementary Figure 25b plots `CLR_minus_DII_pp` and its interval in percentage points, reversing that direction. The 95% confidence intervals use 5,000 patient-bootstrap draws for group means and 2,000 for differences.
- **Figure 6e,f.** We retain cores with at least ten S1 and ten non-S1 tumor cells. The 71 paired cores from 32 patients (16 per group) contribute 5,012 S1 and 29,370 non-S1 cells. Within each core we compare the composition of the ten nearest other cells and protein intensities transformed as `arcsinh(raw/5)`. We average S1 minus non-S1 differences equally across eligible cores per patient. Two-sided tests use 10,000 patient-level sign flips and separate BH adjustments across seven neighbor categories and 54 proteins. `paired_core_support.csv` records eligibility. The `e_*` and `f_*` tables give the core means, patient means, differences and test results.

## Optional reconstruction from external inputs

Use the [state analysis environment](../../../environment_crc_states.yml) with the full CRC cohort in the same cell order across inputs. The metadata CSV needs `cell_id`, `donor`, `sample`, `type`, `case` (0 for CLR, 1 for DII) and `group`. Use the H5AD observation name for `cell_id` (the `cell_id_exact` column of `d_tumor_cells.csv.gz`). Each NPZ must store `obs_names` and the 20-dimensional niche embedding `s`. The H5AD must contain `layers['raw_intensity']`, `obsm['spatial']` and the observation columns `cell_type`, `patient_spot`, `patients` and `groups`. In `groups`, 1 denotes CLR and 2 denotes DII.

```bash
python -m module.analysis.crc_states --metadata metadata.csv \
    --embeddings seed0.npz seed1.npz seed2.npz --output results/states
python -m module.analysis.crc_paired --h5ad crc.h5ad \
    --anchors results/states/anchors.csv.gz --output results/paired
```

To start with the published state assignments, pass `module/analysis/source_data/crc/figure6/d_tumor_cells.csv.gz` to `--anchors` in the second command.
