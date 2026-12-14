"""Run the manuscript NicheEnergy recipes with an explicit ten-seed plan.

Every seed runs in its own process; --dry-run resolves all commands without GPU allocation.
CRC invokes all three stages (100 + 100 + 1 epochs) and saves its target/alignment assets.
"""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time
from .common import DATASETS, config, record, seeds, verify_receipt, write


def train_one(args):
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
        os.environ[variable] = str(args.threads)
    os.environ['JAX_PLATFORMS'] = 'cpu'
    import anndata as ad
    import numpy as np
    import scvi
    import torch
    from pytorch_lightning.utilities.seed import seed_everything
    from nicheenergy import NicheEnergy
    if not torch.cuda.is_available():
        raise RuntimeError('The manuscript training recipe requires a visible GPU')
    torch.set_num_threads(args.threads)
    prepared = args.data_root / args.dataset
    input_receipt = verify_receipt(prepared / 'receipt.json')
    destination = args.output / args.dataset / f'seed_{args.seed}'
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f'Existing run is preserved: {destination}')
    destination.mkdir(parents=True, exist_ok=True)
    cfg = config(args.dataset)
    write(destination / 'started.json', dict(dataset=args.dataset, seed=args.seed, config=cfg,
          smoke_only=bool(args.smoke_epochs), input_receipt=record(prepared / 'receipt.json')))
    try:
        data = ad.read_h5ad(prepared / 'input.h5ad')
        if args.dataset == 'CRC':
            from model.crc import train_crc
            train_crc(data, cfg, args.seed, destination, args.smoke_epochs,
                      frozen_targets=prepared / "targets", rebuild_targets=args.rebuild_crc_targets)
        else:
            NicheEnergy.setup_anndata(data, batch_key='batch')
            graph = NicheEnergy.extract_edge_index_and_distance(data, **cfg['graph'])
            scvi.settings.seed = 0
            seed_everything(args.seed)
            model = NicheEnergy(data, **cfg['model'])
            model.module.dirichlet_encoder_detach = False
            model.module.dirichlet_energy_recompute = False
            training = dict(cfg['train'])
            if args.smoke_epochs:
                training['max_epochs'] = min(training['max_epochs'], args.smoke_epochs)
            begin = time.monotonic()
            losses, validation = model.train(graph, **training)
            torch.cuda.synchronize()
            for symbol, representation in [('z', 'intrinsic'), ('s', 'interaction')]:
                values = np.asarray(model.get_latent_representation(graph, representation_kind=representation, give_mean=True), dtype=np.float32)
                if values.shape != (data.n_obs, 20) or not np.isfinite(values).all():
                    raise ValueError('Nonfinite or incorrectly shaped representation')
                np.save(destination / f'{symbol}.npy', values, allow_pickle=False)
            torch.save(dict(state_dict=model.module.cpu().state_dict(), config=cfg), destination / 'checkpoint.pt')
            np.savez_compressed(destination / 'losses.npz', train=np.asarray(losses, dtype=float), validation=np.asarray([float(x) for x in validation]))
            write(destination / 'training.json', dict(epochs=len(losses), seconds=time.monotonic() - begin, training=training))
        np.save(destination / 'obs_names.npy', np.asarray(data.obs_names.astype(str), dtype=str), allow_pickle=False)
        outputs=[record(p, relative_to=destination) for p in sorted(destination.rglob('*')) if p.is_file() and p.name != 'receipt.json']
        write(destination / 'receipt.json', dict(status='COMPLETE', dataset=args.dataset, method='NicheEnergy',
              seed=args.seed, n_obs=data.n_obs, smoke_only=bool(args.smoke_epochs),
              full_protocol_run=not bool(args.smoke_epochs), manuscript_adoption=False, config=cfg, input_receipt=input_receipt, outputs=outputs))
    except Exception as exc:
        import traceback
        write(destination / 'failure.json', dict(status='TRAINING_FAILED', error=repr(exc), traceback=traceback.format_exc()))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=DATASETS, required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seeds', default='0-9')
    parser.add_argument('--seed', type=int, help=argparse.SUPPRESS)
    parser.add_argument('--gpu', default='0', help='Visible GPU ID for this new execution; no server-specific restriction')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--smoke-epochs', type=int, help='Short execution test; output is explicitly not a manuscript run')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--rebuild-crc-targets', action='store_true', help='Recompute label-free CRC multi-hop expression targets directly from input.h5ad before training')
    parser.add_argument('--fail-fast', action='store_true', help='Stop after a failed seed; default attempts every requested seed')
    args = parser.parse_args()
    if args.threads < 1 or (args.smoke_epochs is not None and args.smoke_epochs < 1):
        parser.error("threads and smoke-epochs must be positive")
    if args.seed is not None:
        if args.seed not in range(10):
            parser.error('seed must be from 0 to 9')
        train_one(args)
        return
    attempts = []
    for seed in seeds(args.seeds):
        command=[sys.executable, '-m', 'model.benchmarking.train', '--dataset', args.dataset,
            '--data-root', str(args.data_root), '--output', str(args.output), '--seed', str(seed),
            '--gpu', args.gpu, '--threads', str(args.threads)]
        if args.smoke_epochs:
            command += ['--smoke-epochs', str(args.smoke_epochs)]
        if args.rebuild_crc_targets:
            command += ['--rebuild-crc-targets']
        print(' '.join(command), flush=True)
        if not args.dry_run:
            completed = subprocess.run(command, check=False)
            attempts.append(dict(seed=seed, returncode=completed.returncode, status="COMPLETE" if completed.returncode == 0 else "FAILED"))
            if completed.returncode and args.fail_fast:
                break
    if not args.dry_run:
        write(args.output / args.dataset / "seed_batch_summary.json", dict(dataset=args.dataset, requested_seeds=seeds(args.seeds), attempts=attempts, manuscript_adoption=False))
        if any(item["returncode"] for item in attempts):
            raise SystemExit(1)

if __name__ == '__main__':
    main()
