# Study inputs

Set `NICHEENERGY_DATA_ROOT` to an external directory containing the dataset inputs
listed in `benchmark_inputs.json`. Input checksums, cell counts and observation
ordering are verified automatically during preparation. Original study accessions
and public data links are summarized in `benchmark_original_studies.csv`.

Running `python -m model.benchmarking.prepare` writes label-free `input.h5ad`,
separate evaluation annotations in `obs.csv.gz`, observation IDs and a checksum
receipt under the working directory (`~/nicheenergy_work/prepared/<DATASET>` by default).

For CRC CODEX, preparation stages the two label-free multi-hop expression target
arrays (`auxiliary.npy` and `raw_twohop.npy`, described in
`benchmark_auxiliary_assets.json`) from `NICHEENERGY_DATA_ROOT/crc_targets/` when
present, or constructs them directly from `input.h5ad` if `crc_targets/` is omitted.
Passing `--rebuild-crc-targets` to `model.benchmarking.train` also recomputes both
arrays directly from `input.h5ad` before training.
