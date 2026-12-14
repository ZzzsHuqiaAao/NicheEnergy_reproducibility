"""Train one shared GraphST on every CRC core using storage-only sparse adapters.

No per-core model fitting, no RNA preprocessing, no cell/niche-label supervision.
The installed original Encoder_sparse supplies every trainable model operation.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path('@WORKSPACE@')
OUT = ROOT / 'results/crc_allcore_refinement_20260924'
INPUT = ROOT / 'SIMVI_reproducibility/Benchmarking_results/CRC_CODEX_all_cores_20260914/input/CRC_codex_valid_niche_all_140_cores.h5ad'
INPUT_SHA = '1e895f7829ac40925e52051dec6debb7785608989a06eeb18ea731823762f064'
CODE = Path(__file__).resolve().parent


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path, payload):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.tmp.{os.getpid()}')
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n')
    os.replace(temporary, path)


def file_record(path):
    return {'path': str(path), 'sha256': sha(path), 'bytes': Path(path).stat().st_size}


def utc():
    return datetime.now(timezone.utc).isoformat()


def parameters(seed):
    return {'seed': seed, 'fit_scope': 'one shared model jointly fitted to all 140 disconnected core subgraphs',
            'n_obs': 253819, 'n_input': 56, 'n_hidden': 64, 'epochs': 600,
            'k': 3, 'lr': .001, 'weight_decay': 0., 'dropout': 0., 'alpha': 10., 'beta': 1.,
            'preprocessing': 'none; exact existing asinh intensity X with all 56 markers',
            'negative_augmentation': 'original GraphST global row permutation each epoch',
            'reported_embedding': '56-dimensional graph decoder reconstruction, row L2 normalized, then global PCA30(random_state=0)',
            'batch_labels_in_training': False, 'cell_type_or_niche_labels_in_training': False,
            'dense_N_by_N_allocations': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', type=int, choices=range(5))
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--preflight', action='store_true', help='CPU-only full input/graph audit, without fitting.')
    parser.add_argument('--output-root', type=Path, default=OUT)
    args = parser.parse_args()
    if args.seed < 0 or (not args.preflight and args.gpu is None):
        parser.error('nonnegative seed and explicit --gpu for fitting are required')
    os.environ['CUDA_VISIBLE_DEVICES'] = '' if args.preflight else str(args.gpu)
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
        os.environ[key] = '4'
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    import anndata as ad
    import numpy as np
    import scipy.sparse as sp
    import torch
    from torch.nn import functional as F
    from sklearn.decomposition import PCA
    from GraphST.model import Encoder_sparse
    from GraphST.preprocess import permutation, fix_seed
    upstream_model = importlib.import_module('GraphST.model')
    upstream_preprocess = importlib.import_module('GraphST.preprocess')
    from graphst_sparse_joint import core_blocked_graphs, torch_sparse, SparseAvgReadout, graphst_objective

    start = time.perf_counter()
    if sha(INPUT) != INPUT_SHA:
        raise RuntimeError('frozen CRC all-core input hash changed')
    adata = ad.read_h5ad(INPUT)
    if adata.shape != (253819, 56) or adata.obs['graph_batch'].nunique() != 140 or adata.obs['batch'].nunique() != 35:
        raise RuntimeError('unexpected all-core input dimensions or group counts')
    row_hash = hashlib.sha256()
    for value in adata.obs_names.astype(str):
        encoded = value.encode(); row_hash.update(len(encoded).to_bytes(8, 'little')); row_hash.update(encoded)
    groups = adata.obs['graph_batch'].astype(str).to_numpy()
    coords = np.asarray(adata.obsm['spatial'])
    features_np = np.asarray(adata.X.toarray() if sp.issparse(adata.X) else adata.X, dtype=np.float32)
    if not np.isfinite(features_np).all():
        raise RuntimeError('nonfinite input features')
    adjacency, readout, graph = core_blocked_graphs(coords, groups, k=3)
    sources = [Path(upstream_model.__file__).resolve(), Path(upstream_preprocess.__file__).resolve(),
               CODE / 'graphst_sparse_joint.py', Path(__file__).resolve()]
    receipt = {'status': 'PREFLIGHT_PASS' if args.preflight else 'running', 'method': 'GraphST_joint',
               'protocol': 'crc_allcore_joint_graphst_sparse_storage_v1', 'seed': args.seed,
               'started_utc': utc(), 'parameters': parameters(args.seed), 'graph': graph,
               'input': file_record(INPUT), 'obs_names_sha256_length_prefixed_utf8': row_hash.hexdigest(),
               'source_files': [file_record(path) for path in sources], 'n_obs': 253819,
               'fit_scope': 'one shared global model', 'physical_gpu': None if args.preflight else args.gpu,
               'graph_setup_seconds': time.perf_counter() - start,
               'memory_estimate': {
                   'avoided_dense_float32_N_squared_GiB': 253819**2 * 4 / 2**30,
                   'sparse_graph_storage_MiB': (adjacency.nnz + readout.nnz) * 20 / 2**20,
                   'one_N_by_hidden_activation_MiB': 253819 * 64 * 4 / 2**20,
                   'one_N_by_input_activation_MiB': 253819 * 56 * 4 / 2**20,
                   'conservative_expected_peak_GiB': '2-8 GiB, not yet measured; native Bilinear/autograd kernels may add temporaries'},
               'label_usage': 'graph_batch for disconnected geometry only; no cell_type/niche in model inputs or loss'}
    if args.preflight:
        target = args.output_root / 'qa/graphst_joint_preflight.json'
        atomic_json(target, receipt)
        print(json.dumps({'status': receipt['status'], 'path': str(target), 'graph': graph,
                          'memory_estimate': receipt['memory_estimate']}, indent=2))
        return
    target = args.output_root / 'comparators/graphst_joint' / f'seed_{args.seed}'
    target.mkdir(parents=True, exist_ok=True)
    if (target / 'receipt.json').exists():
        raise RuntimeError(f'output receipt already exists; inspect instead of overwriting: {target}')
    atomic_json(target / 'started.json', dict(receipt, pid=os.getpid(), argv=sys.argv))
    del adata
    try:
        if not torch.cuda.is_available():
            raise RuntimeError('explicit GPU training requested but CUDA unavailable')
        torch.cuda.reset_peak_memory_stats()
        fix_seed(args.seed)
        features = torch.from_numpy(features_np.copy()).to('cuda:0')
        # Match the constructor get_feature() augmentation RNG draw before train().
        features_a = permutation(features)
        labels = torch.tensor(np.column_stack((np.ones(len(groups)), np.zeros(len(groups)))),
                              dtype=torch.float32, device='cuda:0')
        adj = torch_sparse(adjacency, device='cuda:0')
        mask = torch_sparse(readout, device='cuda:0')
        model = Encoder_sparse(56, 64, mask).to('cuda:0')
        model.read = SparseAvgReadout()
        optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=0.)
        history = []
        torch.cuda.synchronize(); fit_start = time.perf_counter()
        for epoch in range(600):
            model.train()
            features_a = permutation(features)
            outputs = model(features, features_a, adj)
            loss, terms = graphst_objective(outputs, features, labels)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            if not torch.isfinite(loss):
                raise RuntimeError(f'nonfinite loss at epoch {epoch}')
            history.append([epoch + 1, float(loss.detach()), *[float(item.detach()) for item in terms]])
            if epoch == 0 or (epoch + 1) % 25 == 0:
                print(f'GraphST joint seed={args.seed} epoch={epoch+1}/600 loss={history[-1][1]:.6f}', flush=True)
        torch.cuda.synchronize(); receipt['fit_seconds'] = time.perf_counter() - fit_start
        with torch.no_grad():
            model.eval()
            embedding = F.normalize(model(features, features_a, adj)[1], p=2, dim=1).cpu().numpy()
        embedding = np.asarray(embedding, dtype=np.float32)
        if embedding.shape != (253819, 56) or not np.isfinite(embedding).all():
            raise RuntimeError('invalid decoded GraphST embedding')
        pca = PCA(n_components=30, random_state=0)
        scored = pca.fit_transform(embedding).astype(np.float32)
        np.save(target / 'embedding.npy', embedding, allow_pickle=False)
        np.save(target / 'embedding_pca30.npy', scored, allow_pickle=False)
        np.save(target / 'loss_history.npy', np.asarray(history), allow_pickle=False)
        np.savez_compressed(target / 'pca_transform.npz', components=pca.components_, mean=pca.mean_,
                            explained_variance=pca.explained_variance_)
        sp.save_npz(target / 'normalized_adjacency.npz', adjacency)
        sp.save_npz(target / 'directed_readout_mask.npz', readout)
        torch.save(model.state_dict(), target / 'checkpoint.pt')
        receipt.update(status='complete', finished_utc=utc(), gpu_name=torch.cuda.get_device_name(0),
                       total_seconds=time.perf_counter()-start,
                       torch_peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,
                       torch_peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,
                       embedding_shape=list(embedding.shape), scored_embedding_shape=list(scored.shape),
                       outputs=[file_record(target / filename) for filename in
                                ('embedding.npy', 'embedding_pca30.npy', 'loss_history.npy', 'pca_transform.npz',
                                 'normalized_adjacency.npz', 'directed_readout_mask.npz', 'checkpoint.pt')])
        atomic_json(target / 'receipt.json', receipt)
        print(json.dumps({'status': 'complete', 'output': str(target), 'fit_seconds': receipt['fit_seconds']}))
    except Exception as error:
        receipt.update(status='failed', finished_utc=utc(), error=repr(error), total_seconds=time.perf_counter()-start)
        atomic_json(target / 'receipt.json', receipt)
        raise


if __name__ == '__main__':
    main()
