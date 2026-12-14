"""Verify original processed study inputs, reconstruct counts/annotations, and export a portable benchmark input.

Usage: python -m model.benchmarking.prepare --dataset MTG --data-root /path/to/study_inputs --output /path/to/work/prepared
"""
from __future__ import annotations
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from .common import DATASETS, PACKAGE, names_sha, read, record, sha, verify_receipt, write


def load_dataset(dataset, root):
    import anndata as ad
    import numpy as np
    import scipy.sparse as sp
    manifest = read(PACKAGE / 'model/benchmarking/data/benchmark_inputs.json')['datasets'][dataset]
    paths = []
    for item in manifest['inputs']:
        if item['role'] != 'source':
            continue
        path = root / item['relative_path']
        if not path.exists():
            raise FileNotFoundError(f'Missing fixed study input: {path}; see model/benchmarking/data/benchmark_inputs.json')
        if sha(path) != item['sha256']:
            raise ValueError(f'Input checksum differs from manuscript: {path}')
        paths.append(path)
    if dataset == 'MTG':
        sections = [ad.read_h5ad(path) for path in paths]
        a1, a2, a3 = sections
        for index, section in enumerate(sections, 1):
            section.obs['batch'] = f'rep{index}'
        a1.obs['coord'] = a1.obsm['spatial'][:, 1]
        a1.obs['niche'] = 'N1'
        for threshold, label in [(-1500, 'N2'), (-1000, 'N3'), (-200, 'N4'), (350, 'N5')]:
            a1.obs.loc[a1.obs['coord'] > threshold, 'niche'] = label
        a2.obs['coord'] = np.sqrt((a2.obsm['spatial'][:, 0] + 3000)**2 + (a2.obsm['spatial'][:, 1] - 400)**2)
        a2.obs['niche'] = 'N6'
        for threshold, label in [(2100, 'N5'), (3600, 'N4')]:
            a2.obs.loc[a2.obs['coord'] > threshold, 'niche'] = label
        a3.obs['coord'] = np.sqrt((a3.obsm['spatial'][:, 0] - 3000)**2 + (a3.obsm['spatial'][:, 1] - 1300)**2)
        a3.obs['niche'] = 'N6'
        for threshold, label in [(2000, 'N5'), (3900, 'N4'), (4350, 'N3'), (5600, 'N2'), (6000, 'N1')]:
            a3.obs.loc[a3.obs['coord'] > threshold, 'niche'] = label
        data = ad.concat(sections)
        data.obs_names_make_unique()
    else:
        data = ad.read_h5ad(paths[0])
    if dataset == 'CosMx':
        # Preserve the full 19,718-cell ROI. Do not use the old NSF cell filter.
        raw = data.raw.to_adata()[:, data.var_names].copy()
        data.X = raw.X
        data = data[:, data.var['highly_variable']].copy()
        data.X = np.asarray(data.X.toarray() if sp.issparse(data.X) else data.X, dtype=np.float32)
        data.obs['batch'] = 'lymph_node'
    elif dataset == 'WB':
        data.X = data.layers['counts'].copy()
    elif dataset == 'CRC':
        data.obs['patient_spot'] = data.obs['patients'].astype(str) + '_' + data.obs['spots'].astype(str)
    if data.n_obs != manifest['n_obs'] or not data.obs_names.is_unique:
        raise ValueError('Cell count or identity differs from fixed benchmark')
    return data, paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=DATASETS, required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    destination = args.output / args.dataset
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f'Preserve existing preparation: {destination}')
    import anndata as ad
    import numpy as np
    import pandas as pd
    original, inputs = load_dataset(args.dataset, args.data_root)
    expected = read(PACKAGE / 'model/benchmarking/data/benchmark_inputs.json')['datasets'][args.dataset]
    cell_key = 'cluster_L1' if args.dataset in ('MTG', 'STG') else 'cell_type'
    obs = pd.DataFrame({'obs_name': original.obs_names.astype(str),
                        'cell_type': original.obs[cell_key].astype(str).to_numpy(),
                        'niche': original.obs['niche'].astype(str).to_numpy(),
                        'batch': original.obs['batch'].astype(str).to_numpy(),
                        'sample_id': original.obs['patient_spot' if args.dataset == 'CRC' else 'batch'].astype(str).to_numpy(),
                        'spatial_x': original.obsm['spatial'][:, 0], 'spatial_y': original.obsm['spatial'][:, 1]})
    obs['niche_eligible'] = True
    if args.dataset in ('MTG', 'STG'):
        obs['niche_eligible'] = ~obs.cell_type.isin(['oENDO', 'oMURAL'])
    elif args.dataset == 'WB':
        obs['niche_eligible'] = ~obs.niche.isin(['nan', 'NaN', 'None', '', 'unknown', 'Unknown', 'Unassigned'])
    if int(obs.niche_eligible.sum()) != expected['n_niche_eligible']:
        raise ValueError('Reference-label eligibility changed')
    # Do not place biological scoring labels inside the training AnnData.
    keys = ['batch', 'patient_spot'] if args.dataset == 'CRC' else ['batch']
    data = ad.AnnData(original.X.copy(), obs=original.obs[keys].copy(), var=original.var.iloc[:, :0].copy())
    data.obsm['spatial'] = np.asarray(original.obsm['spatial']).copy()
    for key in keys:
        data.obs[key] = data.obs[key].astype(str).astype('category')
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f'.{args.dataset}-', dir=args.output) as temporary:
        staging = Path(temporary) / args.dataset
        staging.mkdir()
        data.write_h5ad(staging / 'input.h5ad')
        obs.to_csv(staging / 'obs.csv.gz', index=False)
        np.save(staging / 'obs_names.npy', np.asarray(data.obs_names.astype(str), dtype=str), allow_pickle=False)
        receipt = dict(status='COMPLETE', dataset=args.dataset,
            n_obs=data.n_obs, n_vars=data.n_vars, n_niche_eligible=int(obs.niche_eligible.sum()),
            obs_names_sha256_length_prefixed_utf8=names_sha(data.obs_names),
            biological_labels_in_training=False, inputs=[record(p) for p in inputs],
            outputs=[record(staging / x, relative_to=staging) for x in ['input.h5ad', 'obs.csv.gz', 'obs_names.npy']],
            preparation_source=record(__file__))
        write(staging / 'receipt.json', receipt)
        if args.dataset == 'CRC':
            from model.crc_assets import prepare_targets
            targets = prepare_targets(args.data_root, staging)
            target_receipt = verify_receipt(targets / 'receipt.json')
            receipt['outputs'].extend(record(targets / item['path'], relative_to=staging)
                                      for item in target_receipt['outputs'])
            receipt['outputs'].append(record(targets / 'receipt.json', relative_to=staging))
            write(staging / 'receipt.json', receipt)
        verify_receipt(staging / 'receipt.json')
        # Publish only after all required inputs, including CRC targets, pass.
        staging.rename(destination)
    print(destination)

if __name__ == '__main__':
    main()
