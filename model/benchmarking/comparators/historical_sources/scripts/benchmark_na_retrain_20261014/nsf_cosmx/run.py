#!/usr/bin/env python3
"""NSF CosMx reruns on every original cell, with fixed historical HVG selection.

Shared NSF math is imported read-only from the separate frozen October14 runner.
Neither its code nor its queue/results are modified. z remains nonspatial and s
remains spatial; the prespecified CosMx scorer uses z, without renaming arrays.
"""
import argparse
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path('@WORKSPACE@')
OUT = ROOT / 'results/benchmark_na_retrain_20261014/nsf_cosmx'
BASE = ROOT / 'scripts/nsf_na_rerun_20261014/run.py'
SOURCE = ROOT / 'SIMVI_reproducibility/datasets/cosmx_lymph/lymph_node_niche_annotated.h5ad'
LOADER = ROOT / 'SIMVI_reproducibility/benchmarking/cosmx_lymph/_load_cosmx.py'
ORIGINAL = ROOT / 'SIMVI_reproducibility/benchmarking/cosmx_lymph/nsf.py'
LIBS = ROOT / 'envs/nsf_cuda11_libs_20261014/nvidia'
PROTOCOL = dict(dataset='CosMx', n_cells=19718, epochs=1000, inducing=500,
                likelihood='gau', L=16, T=8, batch_size=512, nugget=1e-4,
                length_scale=.1, learning_rate=.001, shrinkage=.3,
                S=3, maxtry=10, scoring_representation='z',
                z_semantics='nonspatial factor posterior draw',
                s_semantics='spatial GP posterior draw')


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def configure(args):
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
        os.environ[key] = '4'
    for key, folder in [('NUMBA_CACHE_DIR', 'numba'), ('MPLCONFIGDIR', 'mpl')]:
        target = OUT / 'cache' / folder
        target.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(target)
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '1'
    os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    os.environ['CUDA_VISIBLE_DEVICES'] = '' if args.phase == 'prepare' else str(args.gpu)
    os.environ['PYTHONHASHSEED'] = str(args.seed)
    libraries = [str(p) for p in sorted(LIBS.glob('*/lib'))]
    if args.phase != 'prepare' and len(libraries) < 7:
        raise RuntimeError('Expected the previously verified isolated CUDA11 runtime')
    if os.environ.get('NSF_COSMX_RUNTIME_REEXEC') != '1':
        os.environ['LD_LIBRARY_PATH'] = ':'.join(libraries)
        os.environ['NSF_COSMX_RUNTIME_REEXEC'] = '1'
        os.execv(sys.executable, [sys.executable, '-u', str(Path(__file__).absolute()), *sys.argv[1:]])
    sys.path.insert(0, str(ROOT / 'nsf-paper'))


def prepare(base):
    import numpy as np
    import pandas as pd
    import scanpy as sc
    from scipy import sparse
    from utils.preprocess import anndata_to_train_val
    target = OUT / 'input'
    target.mkdir(parents=True, exist_ok=True)
    receipt_path = target / 'receipt.json'
    if receipt_path.exists():
        rec = json.loads(receipt_path.read_text())
        assert rec['status'] == 'PREPARED'
        assert rec['input_sha256'] == base.sha(SOURCE)
        assert rec['prepared_sha256'] == base.sha(target/'training.npz')
        assert rec['base_source_sha256'] == base.sha(BASE)
        print('COSMX_ALL19718_PREPARED_VERIFIED', flush=True)
        return
    started = time.perf_counter()
    original = sc.read_h5ad(SOURCE)
    assert original.shape == (19718, 6195)
    obs_names = original.obs_names.astype(str).to_numpy()
    assert len(np.unique(obs_names)) == 19718
    # Reconstruct the EXACT old unsupervised feature selection, not a new set.
    # These 19714 observations are used only to choose genes; every original
    # observation below is passed to the final likelihood and saved embedding.
    loader = module('historical_cosmx_loader', LOADER)
    feature_reference = loader.load_cosmx_for_nsf()
    assert feature_reference.n_obs == 19714
    feature_reference_ids = feature_reference.obs_names.astype(str).to_numpy()
    omitted_for_selection = np.setdiff1d(obs_names, feature_reference_ids)
    assert set(omitted_for_selection) == {'2187', '2214', '6509', '11729'}
    sc.experimental.pp.recipe_pearson_residuals(feature_reference, inplace=True, batch_key='batch')
    feature_reference = feature_reference[:, feature_reference.var['highly_variable']].copy()
    feature_reference = feature_reference[:, np.argsort(feature_reference.var['highly_variable_rank'])].copy()
    genes = feature_reference.var_names.astype(str).to_numpy()
    assert len(genes) == 1000
    # Restore raw counts for these genes from ALL real original observations.
    # This is a fresh model fit, not inserting or imputing missing embeddings.
    adata = original[:, genes].copy()
    raw_counts = original.raw[:, genes].X.copy()
    adata.X = raw_counts
    adata.obs['batch'] = pd.Categorical(['lymph_node'] * len(adata))
    detected = np.asarray((raw_counts > 0).sum(axis=1)).ravel()
    counts_total = np.asarray(raw_counts.sum(axis=1)).ravel()
    sc.pp.normalize_total(adata)
    sc.pp.log1p(adata)
    assert np.array_equal(adata.obs_names.astype(str).to_numpy(), obs_names)
    data, _ = anndata_to_train_val(adata, layer=None, nfeat=None, train_frac=1.,
                                  sz='constant', dtp='float32', flip_yaxis=False)
    assert data['Y'].shape == (19718, 1000)
    assert np.isfinite(data['X']).all() and np.isfinite(data['Y']).all()
    assert np.all(data['Y'][counts_total == 0] == 0)
    np.savez(target/'training.npz', X=data['X'], Y=data['Y'])
    np.save(target/'obs_names.npy', np.asarray(obs_names, dtype=str), allow_pickle=False)
    np.save(target/'var_names.npy', np.asarray(genes, dtype=str), allow_pickle=False)
    np.save(target/'feature_selection_obs_names.npy', np.asarray(feature_reference_ids, dtype=str), allow_pickle=False)
    adata.obs.to_csv(target/'obs.csv', index_label='obs_name')
    pd.DataFrame(dict(obs_name=obs_names, n_detected_selected_genes=detected,
                      raw_total_selected_genes=counts_total,
                      feature_selection_excluded=np.isin(obs_names, omitted_for_selection))).to_csv(
                      target/'cell_input_qc.csv', index=False)
    # Independently compare the retained rows' raw counts to the legacy loader
    # and lock the exact selected gene list; no old contemporaneous var sidecar
    # exists, so this is deterministic source reconstruction, not historical ID evidence.
    reference_raw = feature_reference.X
    if sparse.issparse(reference_raw):
        reference_raw = reference_raw.toarray()
    all_raw = raw_counts.toarray() if sparse.issparse(raw_counts) else np.asarray(raw_counts)
    index = pd.Index(obs_names).get_indexer(feature_reference_ids)
    assert np.array_equal(all_raw[index], np.asarray(reference_raw))
    rec = dict(status='PREPARED', dataset='CosMx', prepared_utc=base.now(),
               input=str(SOURCE), input_sha256=base.sha(SOURCE),
               prepared_sha256=base.sha(target/'training.npz'),
               obs_names_sha256=base.sha(target/'obs_names.npy'),
               genes_sha256=base.sha(target/'var_names.npy'), shape=[19718, 1000],
               feature_selection_n_cells=19714,
               feature_selection_only_excluded_ids=omitted_for_selection.tolist(),
               zero_count_training_ids=obs_names[counts_total == 0].tolist(),
               original_n_cells=19718, removed_training_rows=0, padded_embedding_rows=0,
               source_hashes={str(p):base.sha(p) for p in (Path(__file__), LOADER, ORIGINAL)},
               base_source_sha256=base.sha(BASE), protocol=PROTOCOL,
               elapsed_seconds=time.perf_counter()-started,
               row_policy='Every original row trained and scored in original order; feature selection only reconstructs old19714 preprocessing',
               feature_policy='Original source reconstructed old1000genes, frozen before fitting; no score-guided feature choice',
               preprocessing='counts -> fixed old1000genes -> normalize_total(default) -> log1p; real zero row stays zero; native NSF coordinate rescaling',
               labels_used_during_training=[], no_contemporaneous_old_gene_sidecar=True)
    base.save_json(receipt_path, rec)
    print('COSMX_ALL19718_PREPARED', json.dumps(rec), flush=True)


def run(base, args):
    import numpy as np
    tf = base.gpu_setup(args)
    if args.phase == 'witness':
        target = OUT/'environment_witness'/f'gpu{args.gpu}'
        target.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(20261014)
        X = rng.uniform(-2,2,(256,2)).astype(np.float32)
        Y = (.2+rng.gamma(2,1,(256,24))).astype(np.float32)
        # Include a true all-zero observation to witness the CosMx issue without
        # consuming a biological seed or asserting full-model convergence.
        Y[0] = 0
        rec = base.fit_model(X,Y,2,32,0,target,witness=True)
        assert rec['max_loading_change'] > 0
        rec.update(status='NSF_COSMX_ZERO_ROW_WITNESS_PASS', physical_gpu=args.gpu,
                   script_sha256=base.sha(__file__), base_source_sha256=base.sha(BASE),
                   scope='Two model updates with one genuine zero observation; not biological convergence',
                   tensorflow=tf.__version__, finished_utc=base.now())
        base.save_json(target/'receipt.json',rec)
        print('NSF_COSMX_ZERO_ROW_WITNESS_PASS',json.dumps(rec),flush=True)
        return
    target = OUT/'runs'/f'seed_{args.seed}'
    target.mkdir(parents=True,exist_ok=True)
    marker = target/'receipt.json'
    if marker.exists():
        raise RuntimeError('Refuse to overwrite an already attempted seed')
    pre = OUT/'input'
    inp = json.loads((pre/'receipt.json').read_text())
    assert inp['prepared_sha256'] == base.sha(pre/'training.npz')
    assert inp['base_source_sha256'] == base.sha(BASE), 'Frozen shared NSF runner changed'
    ids = np.load(pre/'obs_names.npy',allow_pickle=False)
    assert len(ids) == 19718
    np.save(target/'obs_names.npy',ids,allow_pickle=False)
    rec = dict(status='RUNNING', dataset='CosMx', seed=args.seed,
               started_utc=base.now(),pid=os.getpid(),gpu_physical=args.gpu,
               script_sha256=base.sha(__file__),base_source_sha256=base.sha(BASE),
               obs_names_sha256=base.sha(target/'obs_names.npy'), input=inp, protocol=PROTOCOL,
               source_hashes={str(p):base.sha(p) for parent in ('models','utils')
                              for p in (ROOT/'nsf-paper'/parent).glob('*.py')},
               scoring_representation='z', scoring_n_cells=19718,
               output_name_policy='Do not rename z/s. z is nonspatial, s is spatial in this local implementation.',
               eligibility_note='Every valid run retained, no score selection and no automatic paper adoption')
    base.save_json(marker,rec)
    start = time.perf_counter()
    try:
        with np.load(pre/'training.npz',allow_pickle=False) as loaded:
            X,Y=loaded['X'],loaded['Y']
        rec.update(base.fit_model(X,Y,1000,500,args.seed,target))
        rec['status']='COMPLETE'
    except BaseException as exc:
        rec.update(status='FAILED',error_type=type(exc).__name__,error=str(exc),traceback=traceback.format_exc())
        traceback.print_exc()
    rec.update(finished_utc=base.now(),elapsed_seconds=time.perf_counter()-start)
    base.save_json(marker,rec)
    print(rec['status'],'CosMx',args.seed,flush=True)
    if rec['status']!='COMPLETE':
        raise SystemExit(1)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',required=True,choices=('prepare','witness','train'))
    parser.add_argument('--gpu',type=int,choices=(1,2,3,4),default=1)
    parser.add_argument('--seed',type=int,choices=range(10),default=0)
    args=parser.parse_args()
    configure(args)
    base=module('frozen_nsf_na_runner',BASE)
    if args.phase=='prepare':
        prepare(base)
    else:
        run(base,args)


if __name__=='__main__':
    main()
