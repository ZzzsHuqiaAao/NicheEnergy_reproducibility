"""CRC all-core DECIPHER: frozen settings, corrected graph batching, one model.

--preflight performs CPU-only full-size graph and metadata checks, no MNN or fit.
Actual training is launched explicitly with --gpu. All artifacts are isolated.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import inspect
import json
import os
import re
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'results/crc_allcore_refinement_20260924'
OLD = ROOT / 'SIMVI_reproducibility/Benchmarking_results/CRC_CODEX_all_cores_20260914'
INPUT = OLD / 'input/CRC_codex_valid_niche_all_140_cores.h5ad'
INPUT_SHA = '1e895f7829ac40925e52051dec6debb7785608989a06eeb18ea731823762f064'
OLD_CODE = ROOT / 'SIMVI_reproducibility/benchmarking/crc_codex_all_cores_20260914'


def sha(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.tmp.{os.getpid()}')
    temp.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    os.replace(temp, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--gpu', type=int, choices=range(5))
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--num-workers', type=int, choices=(0,8), default=8,
                        help='Runtime-only loader adaptation; use 0 on the 64MiB shared-memory host')
    parser.add_argument('--attempt', help='New output suffix; required for a runtime-adapted retry')
    args = parser.parse_args()
    if not args.preflight and args.gpu is None:
        parser.error('Training requires an explicit --gpu')
    if args.attempt is not None and not re.fullmatch(r'[a-z0-9_-]+', args.attempt):
        parser.error('--attempt must contain only lowercase letters, digits, underscore or hyphen')
    if args.num_workers != 8 and not args.attempt:
        parser.error('A runtime-adapted retry requires a new --attempt suffix; never overwrite the original')
    os.environ['CUDA_VISIBLE_DEVICES'] = '' if args.preflight else str(args.gpu)
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
        os.environ.setdefault(name, '4')
    import anndata as ad
    import numpy as np
    import pandas as pd
    import torch
    from decipher import DECIPHER
    from decipher.graphic.build import build_graph
    from decipher.utils import CFG
    from decipher_core_graph import array_sha, audit_core_graph, build_core_graph, guarded_fit
    sys.path.insert(0, str(OLD_CODE))
    from benchmark_definitions import frozen_parameters
    parameters = frozen_parameters('DECIPHER', args.seed)
    if sha(INPUT) != INPUT_SHA:
        raise RuntimeError('Frozen all-core input changed')
    package_root = Path(inspect.getfile(DECIPHER)).resolve().parent
    sources = {str(p): sha(p) for p in sorted(package_root.rglob('*.py'))}
    sources[str(Path(__file__).resolve())] = sha(__file__)
    helper = Path(__file__).with_name('decipher_core_graph.py')
    sources[str(helper)] = sha(helper)
    sources[str(OLD_CODE / 'benchmark_definitions.py')] = sha(OLD_CODE / 'benchmark_definitions.py')
    started = time.time()
    suffix = '' if args.attempt is None else '_' + args.attempt
    job = OUT / ('preflight/decipher' + suffix if args.preflight else f'gpu_runs/decipher/seed_{args.seed}' + suffix)
    job.mkdir(parents=True, exist_ok=False)
    receipt = dict(status='RUNNING', method='DECIPHER', seed=args.seed,
                   scope='one joint model; all 253819 valid-niche cells, 35 patient MNN batches, 140 core graphs',
                   input_path=str(INPUT), input_sha256=INPUT_SHA, parameters=parameters,
                   parameter_source=str(OLD_CODE / 'benchmark_definitions.py'),
                   source_sha256=sources, cpu_preflight_only=args.preflight,
                   attempt=args.attempt, loader_num_workers=args.num_workers,
                   runtime_adaptation={'field':'omics.loader.num_workers', 'historical_value':8,
                       'used_value':args.num_workers,
                       'reason':'Avoid PyG CSC shared-memory allocation on 64MiB /dev/shm' if args.num_workers == 0 else 'unchanged',
                       'scientific_hyperparameters_changed':False,
                       'randomness_boundary':'Worker scheduling/augmentation RNG realization may differ; same stochastic objective, not bitwise same training trajectory'},
                   gpu_physical_id=args.gpu if not args.preflight else None,
                   executable=sys.executable, started_unix=started)
    try:
        base = ad.read_h5ad(INPUT)
        if base.shape != (253819, 56):
            raise ValueError(f'Input shape changed: {base.shape}')
        for col, levels in (('batch', 35), ('graph_batch', 140)):
            base.obs[col] = base.obs[col].astype(str)
            if base.obs[col].nunique() != levels:
                raise ValueError(f'Unexpected {col} levels')
        # Labels do not enter representation fitting; old cell_type was metadata only.
        base.obs = base.obs[['batch', 'graph_batch']].copy()
        base.obs['__frozen_row_id'] = np.arange(base.n_obs, dtype=np.int64)
        frozen_names = np.asarray(base.obs_names.astype(str), dtype='U')
        receipt['input_obs_names_array_sha256'] = array_sha(frozen_names)
        np.save(job / 'frozen_obs_names.npy', frozen_names)
        if args.preflight:
            graph, checks = build_core_graph(base.obsm['spatial'], base.obs.graph_batch.to_numpy(), CFG.omics.spatial_graph, build_graph)
            np.save(job / 'edge_index.npy', graph.numpy())
            receipt.update(status='PASS_CPU_GRAPH_PREFLIGHT_NOT_TRAINED', graph=checks,
                           resolved_default_config=CFG.to_dict(), patient_mnn_modified=False,
                           note='Only data/graph contract checked; real preprocessing and patient MNN are preserved at training launch')
        else:
            if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
                raise RuntimeError('Exactly one selected CUDA device must be visible')
            receipt['gpu_name'] = torch.cuda.get_device_name(0)
            torch.cuda.reset_peak_memory_stats()
            model = DECIPHER(work_dir=str(job / 'work'), user_cfg={'seed': args.seed})
            receipt['resolved_config_before_runtime_adjustment'] = model.cfg.to_dict()
            model.cfg.omics.loader.num_workers = args.num_workers
            # DECIPHER.__init__ wrote the default config before this explicit
            # runtime adaptation. Preserve it and make recover() see the actual
            # loader setting instead of silently returning to eight workers.
            if args.num_workers != 8:
                import yaml
                config_path = job / 'work/hyperparams.yaml'
                constructor_path = job / 'work/constructor_hyperparams.yaml'
                config_path.rename(constructor_path)
                config_path.write_text(yaml.safe_dump(model.cfg.to_dict(), sort_keys=True))
                receipt['runtime_config_files'] = {
                    'constructor': {'path': str(constructor_path), 'sha256': sha(constructor_path)},
                    'actual': {'path': str(config_path), 'sha256': sha(config_path)},
                }
            if model.cfg.omics.ignore_batch or model.cfg.omics.model.emb_dim != 128:
                raise RuntimeError('Default DECIPHER batch/width contract changed')
            receipt['resolved_config_before_fit'] = model.cfg.to_dict()
            receipt['labels_in_training_obs'] = list(base.obs.columns)
            # Preserve original normalization, patient-wise scaling and MNN.
            model.register_data(base.copy(), split_by='batch', cell_type=None,
                                edge_index=torch.zeros((2, 1), dtype=torch.long))
            processed_rows = model.meta['__frozen_row_id'].to_numpy(dtype=np.int64)
            if not np.array_equal(np.sort(processed_rows), np.arange(base.n_obs)):
                raise RuntimeError('Preprocessing lost or duplicated cells')
            original_batch = base.obs.batch.to_numpy()[processed_rows]
            original_core = base.obs.graph_batch.to_numpy()[processed_rows]
            if not np.array_equal(original_batch, model.meta.batch.to_numpy()) or not np.array_equal(original_core, model.meta.graph_batch.to_numpy()):
                raise RuntimeError('Patient/core row identity mismatch after preprocessing')
            if model.batch is None or len(np.unique(model.batch)) != 35:
                raise RuntimeError('Patient batching/MNN missing')
            model.edge_index, checks = build_core_graph(model.coords, original_core, model.cfg.omics.spatial_graph, build_graph)
            np.save(job / 'work/edge_index.npy', model.edge_index.numpy())
            np.save(job / 'processed_to_frozen_rows.npy', processed_rows)
            receipt.update(graph=checks, patient_mnn_modified=False,
                           n_mnn_valid_cells=len(model.valid_cellidx),
                           mnn_dict_sha256=sha(job / 'work/mnn_dict.pt'),
                           patient_batch_array_sha256=array_sha(np.asarray(model.batch)))
            write_json(job / 'pre_fit_receipt.json', receipt)
            torch.cuda.synchronize()
            fit_start = time.monotonic()
            actual_graph = guarded_fit(model)
            torch.cuda.synchronize()
            receipt['fit_and_inference_seconds'] = time.monotonic() - fit_start
            receipt['actual_spatial_emb_input_graph'] = actual_graph
            outputs = []
            for name, value, width in (('center', model.center_emb, 128), ('nbr', model.nbr_emb, 32)):
                value = np.asarray(value, dtype=np.float32)
                if value.shape != (base.n_obs, width) or not np.isfinite(value).all():
                    raise ValueError(f'Invalid {name} embedding: {value.shape}')
                restored = np.empty_like(value)
                restored[processed_rows] = value
                path = job / f'{name}.npy'
                np.save(path, restored)
                outputs.append(dict(path=str(path), sha256=sha(path), shape=list(restored.shape)))
            receipt.update(status='PASS', outputs=outputs, n_obs=base.n_obs,
                           output_scattered_to_frozen_input_order=True,
                           processed_to_frozen_rows_sha256=array_sha(processed_rows),
                           peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
                           resolved_config_after_fit=model.cfg.to_dict())
        receipt['packages'] = {p: importlib.metadata.version(p) for p in ('anndata','numpy','torch','torch-geometric','scikit-learn')}
        if any(sha(p) != value for p, value in sources.items()):
            raise RuntimeError('Protected implementation source changed during the run')
    except Exception as exc:
        receipt.update(status='FAILED', error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        receipt.update(finished_unix=time.time(), total_seconds=time.time()-started)
        write_json(job / 'receipt.json', receipt)
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
