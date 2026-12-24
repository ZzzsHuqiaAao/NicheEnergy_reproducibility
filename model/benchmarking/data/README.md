# Prepare study inputs

Run from the repository root using the [analysis environment](../../../module/analysis/environment.yml). Keep downloads and generated files outside the repository.

~~~bash
export NICHEENERGY_WORK_ROOT="$HOME/nicheenergy_work"
export NICHEENERGY_DATA_ROOT="$NICHEENERGY_WORK_ROOT/inputs"
RAW="$NICHEENERGY_WORK_ROOT/raw"
DATA="$NICHEENERGY_DATA_ROOT"
mkdir -p "$DATA"/{mtg_merfish,cosmx_lymph} "$RAW"/{stg_merfish,whole_brain_merfish,crc_codex,xenium_breast}
~~~

## Downloads

| Dataset | Files | Save in | Prepared cells × features |
|---|---|---|---:|
| MTG | SIMVI H5ADs [rep1](https://drive.google.com/file/d/1aM31_Zp1CQnipOpCGXtYsfIAChWMIY2P/view), [rep2](https://drive.google.com/file/d/1XIBSxfluaVUxHD2NRrFB-NjsNz8M3Qs9/view), [rep3](https://drive.google.com/file/d/1Nhlm57XGKy-YHqFnS5AFphv3x7CbFygt/view). Keep the original names. | `$DATA/mtg_merfish` | 11,059 × 4,000 |
| CosMx | [lymph_node_niche_annotated.h5ad](https://drive.google.com/file/d/13z9_l3Z9dhFcJ6GMtwfYYBH_rOGQtd-H/view) | `$DATA/cosmx_lymph` | 19,718 × 1,227 |
| STG | [Dryad](https://doi.org/10.5061/dryad.x3ffbg7mw) or [Zenodo](https://zenodo.org/records/6819663). For each of `H20.30.001.STG.4000.expand.rep1`, `rep2` and `rep3`, get `.features.csv`, `.genes.csv` and `.matrix.csv` (nine files). | `$RAW/stg_merfish` | 14,924 × 3,999 |
| Whole brain | [CELLxGENE animal 2](https://datasets.cellxgene.cziscience.com/93c3bb97-ea05-4ee0-a760-a1508cd04612.h5ad). Save as `MERFISH_animal2.h5ad`. | `$RAW/whole_brain_merfish` | 122,564 × 1,120 |
| CRC CODEX | [Mendeley Data](https://doi.org/10.17632/mpjzbtfgfr.1), `CRC_clusters_neighborhoods_markers.csv` | `$RAW/crc_codex` | 253,819 × 56 |

## Benchmarks

MTG and CosMx use the downloaded H5ADs directly. Convert the remaining three datasets once.

~~~bash
python -m model.benchmarking.data.preprocess_stg --input-dir "$RAW/stg_merfish" --output-dir "$DATA/stg_merfish"
python -m model.benchmarking.data.preprocess_wholebrain --input-dir "$RAW/whole_brain_merfish" --output-dir "$DATA/whole_brain_merfish"
python -m model.benchmarking.data.preprocess_crc --input-dir "$RAW/crc_codex" --output-dir "$DATA/crc_codex"
~~~

Use four threads for the CRC auxiliary targets as in the study. PCA rounding can vary across numerical libraries.

~~~bash
export MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
for ds in MTG STG WB CosMx CRC; do
    python -m model.benchmarking.prepare --dataset "$ds" --data-root "$DATA" --output "$NICHEENERGY_WORK_ROOT/prepared"
done
~~~

Each dataset directory contains a training `input.h5ad`, evaluation labels in `obs.csv.gz`, `obs_names.npy` and a checksum receipt. CRC builds both [auxiliary targets](benchmark_auxiliary_assets.json) from the training matrix unless verified arrays are supplied in `$DATA/crc_targets`. The [training notebooks](../../../benchmarking/) reuse prepared inputs.

[Source checksums](source_checksums.json) verify the files used in conversion. [Benchmark inputs](benchmark_inputs.json) lists the original H5AD hashes. Re-encoded STG, whole-brain and CRC files are also accepted if the ordered identifiers, annotations, expression values, layers and spatial coordinates match. See [original studies](benchmark_original_studies.csv) for accessions.

## Xenium breast cancer

Download [xenium_human_breast_cancer_analysis.h5ad](https://drive.google.com/file/d/1Ep4-pZ0ETTvDYLryAj_lSwvC78uT_0-5/view) from NicheCompass and [Cell_Barcode_Type_Matrices.xlsx](https://cdn.10xgenomics.com/raw/upload/v1695234604/Xenium%20Preview%20Data/Cell_Barcode_Type_Matrices.xlsx) from 10x Genomics into `$RAW/xenium_breast`.

~~~bash
python -m module.analysis.preprocess_xenium --input-dir "$RAW/xenium_breast" --output-dir "$DATA/xenium_breast"
~~~

This writes `xenium_human_breast_nichecompass_final.h5ad` (282,363 cells) and matches 10x barcodes within each section. Use `reference.csv` with [xenium_interface](../../../module/analysis/xenium_interface.py) (`--reference`) and `malignant_metadata.csv` with [xenium_population](../../../module/analysis/xenium_population.py) (`--metadata`). Both analyses also require trained embeddings.
