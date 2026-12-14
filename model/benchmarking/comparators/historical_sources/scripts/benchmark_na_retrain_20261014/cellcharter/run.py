"""Native CellCharter protein embedding rerun; frozen before benchmark scoring."""
from __future__ import annotations
import argparse
import ast
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import sys
import time
import traceback
import types
from zipfile import ZipFile

ROOT = Path('@WORKSPACE@')
OUT = ROOT / 'results/benchmark_na_retrain_20261014/cellcharter'
INPUT = ROOT / 'SIMVI_reproducibility/Benchmarking_results/CRC_CODEX_all_cores_20260914/input/CRC_codex_valid_niche_all_140_cores.h5ad'
EVAL_IDX = ROOT / 'SIMVI_reproducibility/Benchmarking_results/CRC_CODEX_all_cores_20260914/manifests/eval_idx_core_balanced_cap200_seed20260914.npy'
CC_WHEEL = ROOT / 'results/biology_v2_20260819/cottrazm_boundary/baseline_comparison/software/cellcharter-0.3.5-py3-none-any.whl'
WHEELS = {
    CC_WHEEL: 'c8fe08da4930704bc10132ca758e7a8c1725e24886f68aaf8f6b968745b2d697',
    OUT / 'wheels/scArches-0.5.9-py3-none-any.whl': '42a8eb5ccdf7942a4b53e16af1d0c4e04646eee98b671014e5425301e86389f2',
    OUT / 'wheels/scHPL-1.0.5-py3-none-any.whl': '1d1ba8464b1853d1d72bc0ad278e51a670a028adb3d71264da2e186045bce225',
    OUT / 'wheels/newick-1.9.0-py2.py3-none-any.whl': '25c262ca88a7752b5d759ff5bce7c85d50289ac2b06b13bb340e0a599c05bd02',
    OUT / 'wheels/squidpy-1.6.5-py3-none-any.whl': 'bb2e94c6ecef4ff39b68dc0696a33cf81f3cee46be53ad4a371cb467aa173f8d',
}
MODEL = dict(condition_key='dataset', conditions=['CRC_CODEX'], hidden_layer_sizes=[128,128],
             latent_dim=10, dr_rate=.05, use_mmd=False, recon_loss='mse',
             use_bn=False, use_ln=True, beta=1, mmd_on='z', mmd_boundary=None)
TRAIN = dict(n_epochs=400, lr=.001, eps=.01, batch_size=128, alpha_epoch_anneal=200,
             alpha_kl=1., train_frac=.9, use_stratified_sampling=True, weight_decay=.04,
             n_workers=0, use_early_stopping=True, reload_best=True,
             early_stopping_kwargs=dict(early_stopping_metric='val_unweighted_loss',
                 threshold=0, patience=5, reduce_lr=True, lr_patience=13, lr_factor=.1))

def now(): return datetime.now(timezone.utc).isoformat()

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()

def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.tmp.{os.getpid()}')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    os.replace(temp, path)

def configure(args):
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
        os.environ[key] = '4'
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    os.environ['CUDA_VISIBLE_DEVICES'] = '' if args.phase == 'prepare' else str(args.gpu)
    os.environ['JAX_PLATFORMS'] = 'cpu'
    os.environ['JAX_PLATFORM_NAME'] = 'cpu'
    os.environ['PYTHONHASHSEED'] = str(args.seed)
    for key, name in [('NUMBA_CACHE_DIR','numba'),('MPLCONFIGDIR','matplotlib')]:
        path = OUT / 'cache' / name
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    # Use ordinary scArches import, not modified model code or module stubs.
    for path, expected in WHEELS.items():
        if sha(path) != expected: raise RuntimeError(f'Wheel hash mismatch: {path}')
        if path.name.startswith(('scArches','scHPL','newick')): sys.path.insert(0, str(path))

def official_functions():
    import warnings
    from typing import Optional, Union
    from itertools import chain
    import numpy as np
    import scipy.sparse as sps
    from scipy.sparse import spdiags, csr_matrix
    from scipy.spatial import Delaunay
    from sklearn.metrics.pairwise import euclidean_distances
    from sklearn.neighbors import NearestNeighbors
    from tqdm.auto import tqdm
    import scarches
    assert scarches.__version__ == '0.5.9'
    with ZipFile(CC_WHEEL) as archive:
        trvae_source = archive.read('cellcharter/tl/_trvae.py').decode()
        aggregate_source = archive.read('cellcharter/gr/_aggr.py').decode()
    mod = types.ModuleType('cellcharter_native_trvae_0p3p5')
    sys.modules[mod.__name__] = mod
    exec(compile(trvae_source, str(CC_WHEEL) + '!cellcharter/tl/_trvae.py', 'exec'), mod.__dict__)
    assert issubclass(mod.TRVAE, scarches.models.TRVAE), 'Missing native scArches implementation'
    start = aggregate_source.index('def _aggregate_mean')
    stop = aggregate_source.index('\n\n@d.dedent')
    block = aggregate_source[start:stop]
    ns = dict(warnings=warnings, Optional=Optional, Union=Union, np=np, sps=sps, spdiags=spdiags, tqdm=tqdm)
    exec(compile('from __future__ import annotations\n'+block, str(CC_WHEEL)+'!gr/_aggr.py', 'exec'), ns)
    sq_wheel = OUT / 'wheels/squidpy-1.6.5-py3-none-any.whl'
    with ZipFile(sq_wheel) as archive: sq_source = archive.read('squidpy/gr/_build.py').decode()
    node = next(n for n in ast.parse(sq_source).body if isinstance(n, ast.FunctionDef) and n.name=='_build_connectivity')
    graph_block = ast.get_source_segment(sq_source, node)
    graph_ns = dict(np=np, csr_matrix=csr_matrix, Delaunay=Delaunay, chain=chain,
                    euclidean_distances=euclidean_distances, NearestNeighbors=NearestNeighbors)
    exec(compile('from __future__ import annotations\n'+graph_block, str(sq_wheel)+'!gr/_build.py', 'exec'), graph_ns)
    evidence = dict(scarches_version=scarches.__version__, load_strategy='ordinary scArches import; complete official CellCharter TRVAE module; unmodified dependency-light official graph/aggregation function blocks',
        trvae_source_sha256=hashlib.sha256(trvae_source.encode()).hexdigest(),
        aggregate_block_sha256=hashlib.sha256(block.encode()).hexdigest(),
        squidpy_delaunay_block_sha256=hashlib.sha256(graph_block.encode()).hexdigest(),
        wheels={str(p): h for p,h in WHEELS.items()})
    return mod.TRVAE, ns['_aggregate_neighbors'], graph_ns['_build_connectivity'], evidence

def load_data(witness=False):
    import anndata as ad
    import numpy as np
    a = ad.read_h5ad(INPUT)
    assert a.shape == (253819,56) and a.obs_names.is_unique
    assert a.obs['patients'].nunique()==35 and a.obs['patient_spot'].nunique()==140
    assert np.isfinite(a.X).all()
    if witness:
        # Four separate cores, each with >=128 cells, fixed first128 percore; no labels.
        groups = a.obs['patient_spot'].astype(str).to_numpy()
        chosen = []
        for core in sorted(set(groups)):
            idx = np.flatnonzero(groups==core)
            if len(idx)>=128: chosen.extend(idx[:128])
            if len(chosen)==512: break
        a = a[np.sort(chosen)].copy()
    return a

def prepare_data(a, builder):
    import numpy as np
    import scipy.sparse as sp
    import scanpy as sc
    groups = a.obs['patient_spot'].astype(str).to_numpy()
    x = np.asarray(a.X, dtype=np.float32).copy()
    means, sds, cores = [], [], []
    rows, cols, ds = [], [], []
    xy = np.asarray(a.obsm['spatial'], dtype=np.float64)
    for core in sorted(set(groups)):
        idx = np.flatnonzero(groups==core)
        local = a[idx].copy()
        sc.pp.scale(local, zero_center=True, max_value=None)
        x[idx] = np.asarray(local.X, np.float32)
        means.append(local.var['mean'].to_numpy()); sds.append(local.var['std'].to_numpy()); cores.append(core)
        adj, dist = builder(xy[idx], n_neighs=6, delaunay=True, set_diag=False, return_distance=True)
        coo = adj.tocoo(); mask = coo.data!=0
        rr, cc = coo.row[mask], coo.col[mask]
        rows.append(idx[rr]); cols.append(idx[cc]); ds.append(np.asarray(dist[rr,cc]).ravel())
    r, c, d = np.concatenate(rows), np.concatenate(cols), np.concatenate(ds)
    threshold = float(np.percentile(d[d>0], 99))
    keep = (d <= threshold) & (r != c)
    adj = sp.csr_matrix((np.ones(keep.sum(),bool),(r[keep],c[keep])),shape=(len(a),len(a)))
    assert (adj!=adj.T).nnz==0
    rr,cc = adj.nonzero()
    assert np.sum(groups[rr]!=groups[cc])==0
    assert np.isfinite(x).all()
    # Do not pass biological annotations to TRVAE: only condition and cell IDs.
    import anndata as ad
    import pandas as pd
    train_a = ad.AnnData(x, obs=pd.DataFrame({'dataset':['CRC_CODEX']*len(a)},index=a.obs_names.copy()),var=a.var.iloc[:,:0].copy())
    details = dict(n_obs=len(a),n_markers=a.n_vars,n_cores=len(cores),graph_edges=int(adj.nnz),
        cross_core_edges=0,isolated_nodes=int((np.diff(adj.indptr)==0).sum()),
        long_link_percentile=99.,long_link_threshold=threshold,
        unpruned_directed_edges=int(len(d)),removed_directed_edges=int((~keep).sum()),
        graph_source='unmodified Squidpy1.6.5 _build_connectivity Delaunay branch',
        input_scaling='Scanpy scale per core, zero_center=True, no clipping, ddof=1')
    return train_a, adj, dict(cores=np.array(cores),means=np.array(means),std=np.array(sds)), details

def aggregate_by_core(aggregate, adj, latent, groups):
    import numpy as np
    result = np.zeros((len(latent),40),np.float32)
    for core in sorted(set(groups)):
        idx = np.flatnonzero(groups==core)
        result[idx] = aggregate(adj=adj[idx][:,idx],X=latent[idx],nhood_layers=[0,1,2,3],aggregations=['mean'],disable_tqdm=True)
    assert np.isfinite(result).all() and np.array_equal(result[:,:10],latent)
    return result

def nonnegative_gpu(value):
    value = int(value)
    if value < 0:
        raise argparse.ArgumentTypeError('GPU index must be nonnegative')
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=('train','witness','prepare'),default='train')
    parser.add_argument('--gpu', type=nonnegative_gpu, default=0)
    parser.add_argument('--seed',type=int,choices=range(10),required=True)
    args = parser.parse_args()
    configure(args)
    import numpy as np
    import torch
    import scipy.sparse as sp
    torch.set_num_threads(4); torch.set_num_interop_threads(2)
    target = OUT / ('runs' if args.phase=='train' else args.phase) / f'seed_{args.seed}'
    if args.phase=='witness': target = target / f'gpu_{args.gpu}'
    receipt_path=target/'receipt.json'
    if receipt_path.exists():
        old=json.loads(receipt_path.read_text())
        if args.phase=='train':
            if old['status']!='COMPLETE': raise RuntimeError('Existing incomplete or failed run must be preserved; no implicit retry')
            for name, entry in old['outputs'].items(): assert sha(target/name)==entry['sha256']
            print('EXISTING_COMPLETE_VERIFIED', target, flush=True); return
        target = target / ('repeat_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f'))
        receipt_path=target/'receipt.json'
    target.mkdir(parents=True,exist_ok=True)
    started=time.perf_counter()
    receipt=dict(status='RUNNING',method='CellCharter',dataset='CRC',phase=args.phase,seed=args.seed,
        started_utc=now(),pid=os.getpid(),physical_gpu=args.gpu,script_sha256=sha(__file__),
        protocol_sha256=sha(OUT/'PROTOCOL.md'),env_spec_sha256=sha(OUT/'env-spec.json'),
        input_path=str(INPUT),input_sha256=sha(INPUT),model_parameters=MODEL,train_parameters=TRAIN,
        scoring_representation='embedding.npy (native 40D CellCharter)',
        versions={p:importlib.metadata.version(p) for p in ['torch','numpy','anndata','scanpy','scipy','scikit-learn']})
    save_json(receipt_path,receipt)
    model=None
    try:
        TRVAE,aggregate,builder,evidence=official_functions(); receipt['official_source']=evidence
        if args.phase!='prepare':
            assert torch.cuda.is_available() and torch.cuda.device_count()==1, 'Expected one real CUDA GPU; no CPU fallback'
            torch.cuda.set_device(0); torch.cuda.reset_peak_memory_stats()
            receipt['gpu_name']=torch.cuda.get_device_name(0)
            x=torch.ones((16,16),device='cuda'); assert float((x@x)[0,0])==16
        random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)
        a=load_data(args.phase=='witness')
        train_a,adj,scaling,details=prepare_data(a,builder)
        receipt['preprocessing']=details
        names=np.asarray(a.obs_names.astype(str),dtype=str); np.save(target/'obs_names.npy',names,allow_pickle=False)
        np.save(target/'var_names.npy',np.asarray(a.var_names.astype(str),dtype=str),allow_pickle=False)
        a.obs.to_csv(target/'obs.csv'); sp.save_npz(target/'spatial_graph.npz',adj)
        np.savez_compressed(target/'scaling.npz',**scaling)
        receipt['preprocessing_seconds']=time.perf_counter()-started; save_json(receipt_path,receipt)
        if args.phase=='prepare':
            receipt['status']='PREPARED'; save_json(receipt_path,receipt); return
        model=TRVAE(train_a,**MODEL)
        initial={k:v.detach().cpu().clone() for k,v in model.model.state_dict().items()}
        params=dict(TRAIN); params['seed']=args.seed
        if args.phase=='witness': params.update(n_epochs=2,alpha_epoch_anneal=2,use_early_stopping=False,reload_best=False)
        receipt['actual_train_parameters']=params
        train_start=time.perf_counter(); print('CELLCHARTER_NATIVE_TRAIN_START',args.seed,len(a),flush=True)
        model.train(**params)
        torch.cuda.synchronize(); receipt['training_seconds']=time.perf_counter()-train_start
        assert next(model.model.parameters()).is_cuda
        history={k:np.asarray(v) for k,v in model.trainer.logs.items()}
        assert history and all(np.isfinite(v).all() for v in history.values()), 'Nonfinite recorded loss'
        changed=max(float((v.detach().cpu()-initial[k]).abs().max()) for k,v in model.model.state_dict().items())
        assert changed>0, 'No actual parameter updates'
        latent=np.asarray(model.get_latent(train_a.X,train_a.obs['dataset']),np.float32)
        assert latent.shape==(len(a),10) and np.isfinite(latent).all()
        embedding=aggregate_by_core(aggregate,adj,latent,a.obs['patient_spot'].astype(str).to_numpy())
        np.save(target/'latent.npy',latent,allow_pickle=False);np.save(target/'embedding.npy',embedding,allow_pickle=False)
        np.savez_compressed(target/'training_history.npz',**history)
        torch.save(dict(model_state_dict=model.model.state_dict(),optimizer_state_dict=model.trainer.optimizer.state_dict(),
            model_parameters=MODEL,train_parameters=params,seed=args.seed,epoch=model.trainer.epoch,
            torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()),target/'checkpoint.pt')
        receipt.update(status='COMPLETE',finished_utc=now(),elapsed_seconds=time.perf_counter()-started,
            epochs_completed=int(model.trainer.epoch+1),best_epoch=model.trainer.best_epoch,
            maximum_parameter_change=changed,parameter_device=str(next(model.model.parameters()).device),
            peak_gpu_allocated_bytes=int(torch.cuda.max_memory_allocated()),
            embedding_shape=list(embedding.shape),loss_last={k:float(v[-1]) for k,v in history.items()},
            outputs={name:dict(sha256=sha(target/name),bytes=(target/name).stat().st_size) for name in
                ['embedding.npy','latent.npy','obs_names.npy','var_names.npy','obs.csv','spatial_graph.npz','scaling.npz','training_history.npz','checkpoint.pt']})
        save_json(receipt_path,receipt)
        print('CELLCHARTER_CRC_GPU_WITNESS_PASS' if args.phase=='witness' else 'CELLCHARTER_CRC_TRAIN_COMPLETE',json.dumps(receipt),flush=True)
    except BaseException as exc:
        if model is not None and model.trainer is not None:
            np.savez_compressed(target/'failed_training_history.npz',**{k:np.asarray(v) for k,v in model.trainer.logs.items()})
        receipt.update(status='FAILED',finished_utc=now(),elapsed_seconds=time.perf_counter()-started,
                       error_type=type(exc).__name__,error=str(exc),traceback=traceback.format_exc())
        save_json(receipt_path,receipt); raise

if __name__=='__main__': main()
