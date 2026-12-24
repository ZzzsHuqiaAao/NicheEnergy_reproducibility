"""Stage or construct the label-free CRC multi-hop expression targets.

The target arrays are derived directly from the prepared protein expression matrix
and within-core 3-NN spatial graphs without biological labels. When precomputed
target files are supplied under ``NICHEENERGY_DATA_ROOT/crc_targets/``, their
checksums and row order are verified; otherwise, both arrays are constructed
directly from ``input.h5ad``.
"""
from __future__ import annotations
from pathlib import Path
import shutil
from model.benchmarking.common import PACKAGE, read, record, sha, verify_receipt, write


def targets_present(directory, manifest=None) -> bool:
    if directory is None:
        return False
    manifest = manifest or read(PACKAGE / 'model/benchmarking/data/benchmark_auxiliary_assets.json')
    base = Path(directory)
    return base.is_dir() and all((base / item['filename']).is_file() for item in manifest['assets'])


def build_targets_from_adata(data):
    import numpy as np
    import scipy.sparse as sp
    import sklearn
    from module import aligned_skip
    from .crc_targets import core_blocked_graphs, make_target

    if {'niche', 'cell_type'} & set(data.obs.columns):
        raise ValueError('Remove biological scoring labels from training observations')
    core = data.obs['patient_spot'].astype(str).to_numpy()
    x = np.asarray(data.X.toarray() if sp.issparse(data.X) else data.X, dtype=np.float32)
    geometry, _, graph_info = core_blocked_graphs(data.obsm['spatial'], core, k=3)
    geometry = geometry.astype(np.float32).tocsr()
    auxiliary, pca1, info1 = make_target(x, geometry, hops=1)
    target2, pca2, info2 = make_target(x, geometry, hops=2)
    raw = np.array(target2[:, :20], dtype=np.float32, order='C', copy=True)
    raw /= np.float32(aligned_skip.global_rms(raw))
    arrays = {'auxiliary.npy': auxiliary, 'raw_twohop.npy': raw}
    details = dict(
        geometry=geometry,
        pca=dict(
            onehop_components=pca1.components_,
            onehop_mean=pca1.mean_,
            twohop_components=pca2.components_,
            twohop_mean=pca2.mean_,
        ),
        construction=dict(
            labels_used=False,
            graph=graph_info,
            onehop=info1,
            twohop=info2,
            package_version_sklearn=sklearn.__version__,
        ),
    )
    return arrays, details


def validate_targets(directory, obs_hash, manifest=None, *, strict_checksum=True):
    import numpy as np
    manifest = manifest or read(PACKAGE / 'model/benchmarking/data/benchmark_auxiliary_assets.json')
    if obs_hash != manifest['obs_names_sha256_length_prefixed_utf8']:
        raise ValueError('CRC target row order differs from prepared input')
    base = Path(directory)
    receipt_path = base / 'receipt.json'
    if not strict_checksum and receipt_path.is_file():
        target_receipt = verify_receipt(receipt_path)
        if target_receipt.get('obs_names_sha256_length_prefixed_utf8') != obs_hash:
            raise ValueError('CRC target receipt observation order differs from prepared input')
    arrays = {}
    for item in manifest['assets']:
        path = base / item['filename']
        if not path.exists():
            raise FileNotFoundError(f'Missing CRC target: {path}; see model/benchmarking/data/README.md')
        if (strict_checksum or not receipt_path.is_file()) and sha(path) != item['sha256']:
            raise ValueError(f'CRC target checksum differs: {path}')
        value = np.load(path, allow_pickle=False)
        if list(value.shape) != item['shape'] or str(value.dtype) != item['dtype'] or not np.isfinite(value).all():
            raise ValueError(f'Invalid CRC target array: {path}')
        arrays[item['filename']] = value
    return arrays


def prepare_targets(data_root, prepared, *, rebuild=False):
    import anndata as ad
    import numpy as np
    import scipy.sparse as sp

    prepared = Path(prepared)
    receipt = verify_receipt(prepared / 'receipt.json')
    manifest = read(PACKAGE / 'model/benchmarking/data/benchmark_auxiliary_assets.json')
    if receipt['dataset'] != 'CRC' or receipt['n_obs'] != manifest['n_obs']:
        raise ValueError('CRC targets require the full prepared CRC input')
    source, = receipt['inputs']
    if source['sha256'] not in manifest['input_source_sha256']:
        inputs = read(PACKAGE / 'model/benchmarking/data/benchmark_inputs.json')
        expected, = inputs['datasets']['CRC']['inputs']
        if (expected['sha256'] not in manifest['input_source_sha256'] or
                source.get('content_sha256') != expected['content_sha256']):
            raise ValueError('Prepared CRC input source differs from target provenance')
    obs_hash = receipt['obs_names_sha256_length_prefixed_utf8']
    destination = prepared / 'targets'
    destination.mkdir(exist_ok=True)
    frozen_dir = (Path(data_root) / 'crc_targets') if data_root is not None else None

    if not rebuild and targets_present(frozen_dir, manifest):
        validate_targets(frozen_dir, obs_hash, manifest, strict_checksum=True)
        for item in manifest['assets']:
            target = destination / item['filename']
            if target.exists() and sha(target) != item['sha256']:
                raise FileExistsError(f'Preserve different existing target: {target}')
            if not target.exists():
                shutil.copy2(frozen_dir / item['filename'], target)
        mode = 'precomputed_targets'
    else:
        data = ad.read_h5ad(prepared / 'input.h5ad')
        arrays, details = build_targets_from_adata(data)
        for item in manifest['assets']:
            value = arrays[item['filename']]
            if list(value.shape) != item['shape'] or str(value.dtype) != item['dtype'] or not np.isfinite(value).all():
                raise ValueError(f"Constructed CRC target array invalid: {item['filename']}")
            np.save(destination / item['filename'], value, allow_pickle=False)
        sp.save_npz(destination / 'normalized_adjacency.npz', details['geometry'])
        np.savez_compressed(destination / 'pca.npz', **details['pca'])
        write(destination / 'construction.json', details['construction'])
        mode = 'computed_from_input'

    write(destination / 'receipt.json', dict(status='COMPLETE', dataset='CRC', mode=mode,
        labels_used=False, obs_names_sha256_length_prefixed_utf8=obs_hash,
        input_source_sha256=[source['sha256']],
        outputs=[record(destination / x['filename'], relative_to=destination) for x in manifest['assets']]))
    return destination


def compare_rebuilt(rebuilt, frozen):
    """Compare freshly computed CRC target arrays against precomputed arrays."""
    import numpy as np
    report = {name: dict(exact=bool(np.array_equal(rebuilt[name], value)),
              max_absolute_difference=float(np.max(np.abs(rebuilt[name] - value))))
              for name, value in frozen.items()}
    return dict(exact=all(x['exact'] for x in report.values()), arrays=report)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=None)
    parser.add_argument('--prepared', type=Path, required=True)
    parser.add_argument('--rebuild', action='store_true')
    args = parser.parse_args()
    print(prepare_targets(args.data_root, args.prepared, rebuild=args.rebuild))


if __name__ == '__main__':
    main()
