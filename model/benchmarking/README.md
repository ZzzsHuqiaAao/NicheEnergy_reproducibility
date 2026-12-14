# Training support

The notebooks in `../../benchmarking/` prepare study inputs and train NicheEnergy
for seeds 0–9: `nicheenergy_baseline_mtg.ipynb`, `nicheenergy_baseline_stg.ipynb`,
`nicheenergy_baseline_wholebrain.ipynb`, `nicheenergy_baseline_cosmx.ipynb`, and
`nicheenergy_baseline_crc.ipynb`.
Default execution displays recorded scores; set `RUN_TRAINING=True` for new runs.
Set `NICHEENERGY_DATA_ROOT` and `NICHEENERGY_WORK_ROOT` outside the repository.
The JSON recipes are in `configs/`; input contracts are in `data/`.

Method notebooks call comparator drivers in dedicated environments.
`comparators/` contains the archived drivers, additional dataset routes,
external asset requirements, and source references.
