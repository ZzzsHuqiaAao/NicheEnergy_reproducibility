"""Prepare the NicheCompass Xenium counts and section-matched 10x annotations."""
import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

from model.benchmarking.data.inputs import check_source

MALIGNANT = {
    'DCIS_1': 'DCIS_1', 'DCIS_2': 'DCIS_2',
    'Invasive_Tumor': 'Invasive', 'Prolif_Invasive_Tumor': 'Invasive',
}


def annotations(obs, workbook):
    section = obs['replicates']
    if not obs.index.is_unique or set(section) != {'Rep_1', 'Rep_2'}:
        raise ValueError('Expected unique observation names and both Xenium sections.')
    identity = pd.Series(index=obs.index, dtype=object)
    with pd.ExcelFile(workbook) as book:
        for i in (1, 2):
            sheet = book.parse(f'Xenium R{i} Fig1-5 (supervised)', usecols=['Barcode', 'Cluster'])
            labels = sheet.set_index('Barcode', verify_integrity=True)['Cluster']
            cells = obs.loc[section == f'Rep_{i}', 'cell_id']
            identity.loc[cells.index] = cells.map(labels)
    if identity.isna().any():
        raise ValueError('Missing section-specific 10x annotations.')
    reference = pd.DataFrame({'obs_name': obs.index, 'identity': identity})
    tumor = pd.DataFrame({'cell_id': obs.index, 'section': section, 'reference': identity.map(MALIGNANT)})
    return reference, tumor.dropna(subset=['reference'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()

    h5ad = check_source(args.input_dir / 'xenium_human_breast_cancer_analysis.h5ad')
    workbook = check_source(args.input_dir / 'Cell_Barcode_Type_Matrices.xlsx')
    data = ad.read_h5ad(h5ad)
    for column in ('cell_type', 'niche', 'batch'):
        data.obs[column] = data.obs[column].astype('category')
    counts = data.layers['counts'].tocsr(copy=True)
    counts.data = np.rint(counts.data).astype(np.int32)
    data.layers['counts'] = counts
    data.X = counts.copy()
    reference, tumor = annotations(data.obs, workbook)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    data.write_h5ad(args.output_dir / 'xenium_human_breast_nichecompass_final.h5ad')
    reference.to_csv(args.output_dir / 'reference.csv', index=False)
    tumor.to_csv(args.output_dir / 'malignant_metadata.csv', index=False)


if __name__ == '__main__':
    main()
