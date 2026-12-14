# Study inputs

Set `NICHEENERGY_DATA_ROOT` to an external folder with the exact inputs named in
`benchmark_inputs.json`. Their hashes, cell counts and observation order are checked.
Original study links are in `benchmark_original_studies.csv`; permanent download
links for these exact processed inputs are pending.

Preparation writes label-free `input.h5ad`, separate scoring labels in `obs.csv.gz`,
observation IDs and a checksum receipt under the external working directory.

CRC also requires the two frozen expression-derived arrays listed in
`benchmark_auxiliary_assets.json`, under `NICHEENERGY_DATA_ROOT/crc_targets/`.
The default CRC training route checks their hashes and row order. Optional
`--rebuild-crc-targets` must match them exactly before training can proceed.
