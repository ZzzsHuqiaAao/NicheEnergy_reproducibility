# CRC CODEX cohort analyses

## Reproduce Figure 6, Supplementary Fig. 23 and Supplementary Table 1

Run this command from the repository root in the [analysis environment](../../../environment.yml).

```bash
python -m analysis.crc_panels --output results
```

[CRC notebook](../../../../../analysis/crc.ipynb)

## Optional reconstruction from external inputs

Use the [state analysis environment](../../../environment_crc_states.yml) with the full CRC cohort in the same cell order across inputs. The metadata CSV needs `cell_id`, `donor`, `sample`, `type`, `case` (0 for CLR, 1 for DII) and `group`. Use the H5AD observation name for `cell_id` (the `cell_id_exact` column of `d_tumor_cells.csv.gz`). Each NPZ must store `obs_names` and the 20-dimensional niche embedding `s`. The H5AD must contain `layers['raw_intensity']`, `obsm['spatial']` and the observation columns `cell_type`, `patient_spot`, `patients` and `groups`. In `groups`, 1 denotes CLR and 2 denotes DII.

```bash
python -m module.analysis.crc_states --metadata metadata.csv \
    --embeddings seed0.npz seed1.npz seed2.npz --output results/states
python -m module.analysis.crc_paired --h5ad crc.h5ad \
    --anchors results/states/anchors.csv.gz --output results/paired
```

To start with the published state assignments, pass `module/analysis/source_data/crc/figure6/d_tumor_cells.csv.gz` to `--anchors` in the second command.
