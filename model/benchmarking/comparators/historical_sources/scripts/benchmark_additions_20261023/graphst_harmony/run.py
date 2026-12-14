#!/usr/bin/env python3
"""Label-blind Harmony postprocessing paired to the adopted GraphST runs.

This isolated addition does not train GraphST or modify manuscript artifacts.
STG retains its adopted raw 3999-dimensional representation; CosMx is an
explicit identity because the declared benchmark cohort has only one batch.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import sys
import time
import traceback
from datetime import datetime, timezone

ROOT = Path('@WORKSPACE@')
OUT = ROOT / 'results/benchmark_additions_20261023/graphst_harmony'
SEEDS = {'MTG': list(range(10)), 'STG': list(range(5)), 'WB': list(range(10)),
         'CosMx': list(range(10)), 'CRC': list(range(3))}
N = {'MTG': 11059, 'STG': 14924, 'WB': 122564, 'CosMx': 19718, 'CRC': 253819}
DIMS = {'MTG': 30, 'STG': 3999, 'WB': 30, 'CosMx': 1000, 'CRC': 30}
HARMONY = dict(theta=2., lamb=1., sigma=.1, nclust=100, tau=0,
               block_size=.05, max_iter_harmony=10, max_iter_kmeans=20,
               epsilon_cluster=1e-5, epsilon_harmony=1e-4,
               plot_convergence=False, verbose=True, cluster_fn='kmeans')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def rec(path):
    path = Path(path)
    return {'path': str(path), 'sha256': sha(path), 'bytes': path.stat().st_size}


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp.' + str(os.getpid()))
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
    tmp.replace(path)


def names_hash(names):
    h = hashlib.sha256()
    for name in names:
        b = str(name).encode('utf8')
        h.update(len(b).to_bytes(8, 'little'))
        h.update(b)
    return h.hexdigest()


def runtime(threads):
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
        os.environ[k] = str(threads)
    os.environ['NUMBA_CACHE_DIR'] = str(OUT / 'cache/numba')
    os.environ['MPLCONFIGDIR'] = str(OUT / 'cache/matplotlib')
    Path(os.environ['NUMBA_CACHE_DIR']).mkdir(parents=True, exist_ok=True)
    Path(os.environ['MPLCONFIGDIR']).mkdir(parents=True, exist_ok=True)


def packages():
    return {k: importlib.metadata.version(k) for k in
            ('numpy', 'pandas', 'scipy', 'scikit-learn', 'harmonypy', 'h5py')}


def source(dataset, seed):
    if dataset in ('MTG', 'STG', 'CosMx'):
        name = 'CosMx_lymph' if dataset == 'CosMx' else dataset
        path = ROOT / f'SIMVI_reproducibility/Benchmarking_results/{name}/embeddings/GraphST{seed}.npy'
        meta = {'MTG': 'SIMVI_reproducibility/Benchmarking_results/MTG/embeddings/mtg_baselines2.h5ad',
                'STG': 'SIMVI_reproducibility/datasets/stg_merfish/stg_concat.h5ad',
                'CosMx': 'SIMVI_reproducibility/datasets/cosmx_lymph/lymph_node_niche_annotated.h5ad'}[dataset]
        return path, ROOT / meta, None
    if dataset == 'WB':
        p = ROOT / f'results/benchmark_na_retrain_20261014/graphst/runs/seed{seed}'
        return p / 'embedding.npy', p / 'obs_names.npy', p / 'train_receipt.json'
    p = ROOT / f'results/crc_allcore_refinement_20260924/comparator_scores/graphst_joint/seed_{seed}'
    return (p / 'scored_representation_pca30.npy',
            ROOT / 'SIMVI_reproducibility/Benchmarking_results/CRC_CODEX_all_cores_20260914/input/CRC_codex_valid_niche_all_140_cores.h5ad',
            ROOT / f'results/crc_allcore_refinement_20260924/comparators/graphst_joint/seed_{seed}/receipt.json')


def load(dataset, seed):
    import h5py
    import numpy as np
    import pandas as pd
    embed, metadata, parent_receipt = source(dataset, seed)
    obs_path = ROOT / f'results/dirichlet_no_z_20261020/data/{dataset}/obs.csv.gz'
    # Read only identifiers and the permitted batch covariate, not outcomes.
    obs = pd.read_csv(obs_path, usecols=[0, 3], index_col=0, keep_default_na=False)
    assert list(obs.columns) == ['batch'], list(obs.columns)
    # CRC patient identifiers are numerals, but Harmony requires categories.
    # Match the existing STAGATE+Harmony wrapper; do not treat patient as numeric.
    obs['batch'] = obs['batch'].astype(str).astype('category')
    names = obs.index.astype(str).to_numpy(dtype=str)
    assert len(names) == N[dataset] and len(set(names)) == len(names)
    if metadata.suffix == '.npy':
        parent_names = np.load(metadata, allow_pickle=False).astype(str)
    else:
        with h5py.File(metadata) as f:
            index_key = f['obs'].attrs.get('_index', '_index')
            parent_names = f['obs'][index_key].asstr()[:]
    assert np.array_equal(parent_names, names), 'Parent/current observation identity or order differs'
    value = np.load(embed, allow_pickle=False)
    assert value.shape[0] == len(names) and value.ndim == 2 and np.isfinite(value).all()
    provenance = {'parent_embedding': rec(embed), 'parent_obs_source': rec(metadata),
                  'current_obs_source': rec(obs_path), 'row_identity': 'exact_same_ids_same_order',
                  'obs_names_sha256_length_prefixed_utf8': names_hash(names)}
    if parent_receipt:
        pr = json.loads(parent_receipt.read_text())
        assert pr['status'] in ('TRAINED', 'complete') and pr['seed'] == seed
        provenance['parent_receipt'] = rec(parent_receipt)
        if dataset == 'WB':
            assert pr['outputs'][str(embed)] == sha(embed)
            assert pr['outputs'][str(metadata)] == sha(metadata)
        else:
            assert pr['obs_names_sha256_length_prefixed_utf8'] == names_hash(names)
            score_meta = embed.parent / 'evaluations/development_core_balanced_cap200/metrics_summary.json'
            pp = json.loads(score_meta.read_text())['postprocessing']
            assert pp['output']['sha256'] == sha(embed)
            provenance['pca_receipt'] = rec(score_meta)
    else:
        provenance['historical_row_provenance_caveat'] = (
            'No contemporaneous embedding-specific ID sidecar; identity reconstructed from '
            'the same archived loader/input used by the adopted GraphST benchmark.')
    if dataset == 'MTG':
        from sklearn.decomposition import PCA
        pca = PCA(n_components=30, random_state=0)
        value = pca.fit_transform(value)
        provenance['parent_transform'] = dict(name='PCA', n_components=30, random_state=0,
                                               actual_solver=pca._fit_svd_solver,
                                               fit_scope='all11059_before_any_label_mask')
    else:
        provenance['parent_transform'] = {'name': 'none', 'reason': 'reuse adopted scored representation'}
    assert value.shape == (N[dataset], DIMS[dataset])
    return np.asarray(value, dtype=np.float64), names, obs, provenance


def harmony(value, obs, seed, nclust=100):
    import harmonypy
    import numpy as np
    assert importlib.metadata.version('harmonypy') == '0.0.10'
    kwargs = dict(HARMONY, nclust=nclust, random_state=seed)
    if obs['batch'].nunique() == 1:
        return value.copy(), {'action': 'single_batch_identity', 'harmony_called': False,
                              'reason': 'No between-batch variation is identifiable with one declared batch'}
    model = harmonypy.run_harmony(value, obs[['batch']], ['batch'], **kwargs)
    corrected = np.asarray(model.Z_corr)
    if corrected.shape == value.T.shape:
        corrected = corrected.T
    assert corrected.shape == value.shape and np.isfinite(corrected).all()
    objectives = np.asarray(model.objective_harmony, dtype=float)
    assert np.isfinite(objectives).all()
    return corrected, {'action': 'harmony_fit_transform', 'harmony_called': True,
                       'iterations': max(0, len(objectives) - 1),
                       'objective_harmony': objectives.tolist(), 'parameters': kwargs,
                       'max_absolute_change': float(np.max(np.abs(corrected - value)))}


def witness(output):
    import numpy as np
    import pandas as pd
    started = time.monotonic()
    output.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(20261023)
    x = rng.normal(size=(600, 16))
    x[300:, :5] += 3
    obs = pd.DataFrame({'batch': ['a'] * 300 + ['b'] * 300})
    y, info = harmony(x, obs, 7, nclust=20)
    y2, info2 = harmony(x, obs, 7, nclust=20)
    z, single = harmony(x, pd.DataFrame({'batch': ['one'] * len(x)}), 7, nclust=20)
    # Native multi-threaded float64 BLAS reductions are not bitwise stable:
    # 30 recorded repeats gave max_abs 7.22e-14, relative Frobenius5.62e-15,
    # while every saved float32 output was bitwise equal. This gate compares
    # every coordinate, every row and the actual benchmark-output precision.
    delta = y - y2
    repeat = dict(float64_bitwise_equal=bool(np.array_equal(y, y2)),
                  max_absolute=float(abs(delta).max()),
                  relative_frobenius=float(np.linalg.norm(delta) / np.linalg.norm(y)),
                  max_row_l2=float(np.linalg.norm(delta, axis=1).max()),
                  float32_bitwise_equal=bool(np.array_equal(y.astype('float32'), y2.astype('float32'))),
                  objective_max_absolute=float(np.max(np.abs(np.asarray(info['objective_harmony'])
                                               - np.asarray(info2['objective_harmony'])))))
    np.save(output / 'repeat.npy', y2, allow_pickle=False)
    dump(output / 'repeat_check.json', repeat)
    assert repeat['max_absolute'] < 1e-11 and repeat['relative_frobenius'] < 1e-12
    assert repeat['max_row_l2'] < 1e-10 and repeat['objective_max_absolute'] < 1e-9
    assert repeat['float32_bitwise_equal'], 'Saved benchmark precision is not deterministic'
    assert info['max_absolute_change'] > 0 and info['iterations'] >= 1
    assert np.array_equal(z, x) and single['harmony_called'] is False
    np.save(output / 'corrected.npy', y, allow_pickle=False)
    receipt = dict(status='PASS', kernel='native_harmonypy_cpu', seeded_repeat=repeat,
                   single_batch_identity_bitwise=True, shape=list(y.shape), fit=info,
                   packages=packages(), elapsed_seconds=time.monotonic() - started,
                   source=rec(__file__), outputs={k: rec(output / k) for k in
                       ('corrected.npy', 'repeat.npy', 'repeat_check.json')})
    dump(output / 'receipt.json', receipt)
    print('GRAPHST_HARMONY_CPU_WITNESS_PASS', str(output / 'receipt.json'), flush=True)


def run(dataset, seed):
    import numpy as np
    if seed not in SEEDS[dataset]:
        raise ValueError('Seed is not in the paired main-analysis roster')
    output = OUT / dataset / f'seed_{seed}'
    marker = output / 'receipt.json'
    if marker.exists():
        previous = json.loads(marker.read_text())
        assert previous['status'] == 'COMPLETE', 'Failed attempt retained; explicit recovery required'
        prior_hash = previous['source']['sha256']
        if prior_hash != sha(__file__):
            archived = list((OUT / 'source_history').glob('run_*.py'))
            assert any(sha(p) == prior_hash for p in archived), 'Unreviewed source drift'
            if prior_hash == '59a1b9593dc4db4614b2414c6d6bc63e52668dfd9c3ca503a66eea0bf7dfaf93':
                assert dataset != 'CRC', 'Old numeric CRC batch path was invalid'
            else:
                # Subsequent edits only admitted audited source-version reuse.
                assert prior_hash in ('16ed83a64aaaa4eca8b9049253fb17ef3741e31d56a570a04cd9784ac9ac5070',
                                      '8a36451c9b7652dbc43af4c9f4e7a2182c23e3a90c4508012bdf1f2c0fb1eddf')
        for v in previous['outputs'].values():
            assert sha(v['path']) == v['sha256']
        print('SKIP_VERIFIED_COMPLETE', dataset, seed, flush=True)
        return
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    receipt = dict(status='RUNNING', dataset=dataset, seed=seed, method='graphst_harmony',
                   display_name='GraphST+Harmony', pid=os.getpid(), manuscript_adopted=False,
                   source=rec(__file__), packages=packages(), device='cpu', threads=4,
                   outcome_labels_used=[], covariates_used=['batch'],
                   started_utc=datetime.now(timezone.utc).isoformat())
    dump(marker, receipt)
    try:
        x, names, obs, provenance = load(dataset, seed)
        corrected, fit = harmony(x, obs, seed)
        # Match the parent dtype for identity; all canonical new metric inputs are float32.
        corrected = np.asarray(corrected, dtype=np.float32, order='C')
        assert corrected.shape == (N[dataset], DIMS[dataset]) and np.isfinite(corrected).all()
        np.save(output / 'embedding.npy', corrected, allow_pickle=False)
        np.save(output / 'obs_names.npy', names, allow_pickle=False)
        receipt.update(status='COMPLETE', n_obs=len(x), shape=list(corrected.shape),
                       batch_counts={str(k): int(v) for k, v in obs.batch.value_counts().items()},
                       parent=provenance, fit=fit,
                       outputs={k: rec(output / k) for k in ('embedding.npy', 'obs_names.npy')})
    except BaseException as exc:
        receipt.update(status='FAILED', error_type=type(exc).__name__, error=str(exc),
                       traceback=traceback.format_exc())
        traceback.print_exc()
    finally:
        receipt.update(elapsed_seconds=time.monotonic() - started,
                       finished_utc=datetime.now(timezone.utc).isoformat())
        dump(marker, receipt)
    print(receipt['status'], dataset, seed, receipt['elapsed_seconds'], flush=True)
    if receipt['status'] != 'COMPLETE':
        raise SystemExit(1)


def inventory():
    import numpy as np
    rows = []
    for ds in SEEDS:
        for seed in range(10):
            path, meta, receipt = source(ds, seed)
            entry = {'dataset': ds, 'seed': seed, 'paired_main_roster': seed in SEEDS[ds],
                     'parent_exists': path.is_file(), 'path': str(path)}
            if path.is_file():
                value = np.load(path, allow_pickle=False, mmap_mode='r')
                entry.update(shape=list(value.shape), finite=bool(np.isfinite(value).all()), sha256=sha(path))
            rows.append(entry)
    dump(OUT / 'parent_inventory.json', {'records': rows, 'paired_seeds': SEEDS,
         'pairing_policy': 'Same adopted GraphST seeds per dataset; do not add STG5-9 or invent CRC3-9',
         'planned_count': sum(map(len, SEEDS.values()))})
    print('INVENTORY_COMPLETE', len(rows), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--phase', required=True, choices=['witness', 'inventory', 'run'])
    ap.add_argument('--dataset', choices=list(SEEDS))
    ap.add_argument('--seed', type=int)
    ap.add_argument('--witness-output', type=Path)
    ap.add_argument('--threads', type=int, default=4, choices=[4])
    args = ap.parse_args()
    runtime(args.threads)
    if args.phase == 'witness':
        if args.witness_output is None:
            ap.error('--witness-output is required and must be a new directory')
        witness(args.witness_output)
    elif args.phase == 'inventory':
        inventory()
    else:
        if args.dataset is None or args.seed is None:
            ap.error('--dataset and --seed are required')
        run(args.dataset, args.seed)


if __name__ == '__main__':
    main()
