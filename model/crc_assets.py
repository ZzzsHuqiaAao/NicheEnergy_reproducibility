"""Check and stage the fixed, label-free CRC targets used by the adopted recipe.

The files are derived data, not trained representations. Their row order is bound
to the prepared input. Rebuilding is available separately and must pass exact
array comparison before it can replace these historical targets.
"""
from pathlib import Path
import shutil
from model.benchmarking.common import PACKAGE, read, record, sha, verify_receipt, write


def validate_targets(directory, obs_hash, manifest=None):
    import numpy as np
    manifest = manifest or read(PACKAGE / 'model/benchmarking/data/benchmark_auxiliary_assets.json')
    if obs_hash != manifest['obs_names_sha256_length_prefixed_utf8']:
        raise ValueError('CRC target row order differs from prepared input')
    arrays = {}
    for item in manifest['assets']:
        path = Path(directory) / item['filename']
        if not path.exists():
            raise FileNotFoundError(f'Missing frozen CRC target: {path}; see model/benchmarking/data/README.md')
        if sha(path) != item['sha256']:
            raise ValueError(f'CRC frozen target checksum differs: {path}')
        value = np.load(path, allow_pickle=False)
        if list(value.shape) != item['shape'] or str(value.dtype) != item['dtype'] or not np.isfinite(value).all():
            raise ValueError(f'Invalid CRC target array: {path}')
        arrays[item['filename']] = value
    return arrays


def prepare_targets(data_root, prepared):
    prepared = Path(prepared)
    receipt = verify_receipt(prepared / 'receipt.json')
    manifest = read(PACKAGE / 'model/benchmarking/data/benchmark_auxiliary_assets.json')
    if receipt['dataset'] != 'CRC' or receipt['n_obs'] != manifest['n_obs']:
        raise ValueError('CRC targets require the full prepared CRC input')
    if not set(manifest['input_source_sha256']).issubset({x['sha256'] for x in receipt['inputs']}):
        raise ValueError('Prepared CRC input source differs from frozen target provenance')
    obs_hash = receipt['obs_names_sha256_length_prefixed_utf8']
    validate_targets(Path(data_root) / 'crc_targets', obs_hash, manifest)
    destination = prepared / 'targets'
    destination.mkdir(exist_ok=True)
    for item in manifest['assets']:
        target = destination / item['filename']
        if target.exists() and sha(target) != item['sha256']:
            raise FileExistsError(f'Preserve different existing target: {target}')
        if not target.exists():
            shutil.copy2(Path(data_root) / item['relative_path'], target)
    write(destination / 'receipt.json', dict(status='COMPLETE', dataset='CRC',
        labels_used=False, obs_names_sha256_length_prefixed_utf8=obs_hash,
        input_source_sha256=manifest['input_source_sha256'],
        outputs=[record(destination / x['filename'], relative_to=destination) for x in manifest['assets']]))
    return destination


def compare_rebuilt(rebuilt, frozen):
    """Fail closed: approximate PCA agreement does not authorize an exact replay."""
    import numpy as np
    report = {name: dict(exact=np.array_equal(rebuilt[name], value),
              max_absolute_difference=float(np.max(np.abs(rebuilt[name] - value))))
              for name, value in frozen.items()}
    return dict(exact=all(x['exact'] for x in report.values()), arrays=report)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--prepared', type=Path, required=True)
    args = parser.parse_args()
    print(prepare_targets(args.data_root, args.prepared))


if __name__ == '__main__':
    main()
