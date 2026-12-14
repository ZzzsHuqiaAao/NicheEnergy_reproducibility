"""Reproducible, instrumented NSF reruns on the three missing benchmark cohorts.

This is the archived NSF-hybrid wrapper, not a change to NicheEnergy. Every
seed has an independent process, every RNG is seeded, and failures persist.
"""
from pathlib import Path
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
import random
import sys
import time
import traceback

ROOT = Path('@WORKSPACE@')
OUT = ROOT / 'results/nsf_na_rerun_20261014'
REPRO = ROOT / 'SIMVI_reproducibility'
LIBS = ROOT / 'envs/nsf_cuda11_libs_20261014/nvidia'
DATASETS = {
    'STG': dict(path='datasets/stg_merfish/stg_concat.h5ad', n=14924, epochs=1000, inducing=500,
                coordinates='archived first/third-section offsets of -/+5000 in both axes'),
    'WB': dict(path='datasets/whole_brain_merfish/MERFISH_animal2_subset_fig25_35_37.h5ad',
               n=122564, epochs=200, inducing=50, coordinates='archived obsm/spatial unchanged'),
    'CRC': dict(path='Benchmarking_results/CRC_CODEX_all_cores_20260914/input/CRC_codex_valid_niche_all_140_cores.h5ad',
                n=253819, epochs=100, inducing=100,
                coordinates='archived CRC NSF convention: raw obsm/spatial, no core separation; cross-core coordinate overlap must be disclosed'),
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b''): h.update(part)
    return h.hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.tmp.{os.getpid()}')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    os.replace(temp, path)


def configure(args):
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
        os.environ[key] = '4'
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '1'
    os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu) if args.phase != 'prepare' else ''
    os.environ['PYTHONHASHSEED'] = str(args.seed)
    libraries = [str(p) for p in sorted(LIBS.glob('*/lib'))]
    if args.phase != 'prepare' and len(libraries) < 7:
        raise RuntimeError('Isolated CUDA11 runtime libraries not yet installed')
    # Dynamic loading paths must be present at process startup, not assigned
    # after TensorFlow has attempted to initialize CUDA.
    if os.environ.get('NSF_RUNTIME_REEXEC') != '1':
        os.environ['LD_LIBRARY_PATH'] = ':'.join(libraries)
        os.environ['NSF_RUNTIME_REEXEC'] = '1'
        os.execv(sys.executable, [sys.executable, '-u', str(Path(__file__).resolve()), *sys.argv[1:]])
    sys.path.insert(0, str(ROOT / 'nsf-paper'))


def seed_all(seed, np, tf):
    from models import sf, cf
    random.seed(seed)
    np.random.seed(seed)
    sf.rng = np.random.default_rng(seed)
    cf.rng = np.random.default_rng(seed)
    tf.random.set_seed(seed)


def gpu_setup(args):
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    devices = tf.config.list_physical_devices('GPU')
    if len(devices) != 1:
        raise RuntimeError(f'Expected exactly one visible GPU, got {devices}; no CPU fallback')
    tf.config.experimental.set_memory_growth(devices[0], True)
    with tf.device('/GPU:0'):
        product = tf.ones((16, 16)) @ tf.ones((16, 16))
    assert 'GPU:0' in product.device and float(product[0, 0]) == 16.0
    return tf


def fit_model(X, Y, epochs, inducing, seed, target, witness=False):
    import numpy as np
    import tensorflow as tf
    from models import sfh
    from utils import misc, training
    from utils.preprocess import prepare_datasets_tf
    seed_all(seed, np, tf)
    N, J = Y.shape
    data = dict(X=X, Y=Y, sz=np.ones((N, 1), np.float32), idx=np.arange(N))
    ds, n, _ = prepare_datasets_tf(data, Dval=None, shuffle=False, batch_size=512)
    # Bound tf.data threads too; default AUTOTUNE can otherwise use the host.
    options = tf.data.Options()
    options.threading.private_threadpool_size = 4
    ds = ds.with_options(options)
    print('INITIALIZING', dict(N=N, J=J, inducing=inducing, seed=seed), flush=True)
    Z = misc.kmeans_inducing_pts(X, inducing)
    model = sfh.SpatialFactorizationHybrid(N=N, J=J, L=16, Z=Z, T=8,
        lik='gau', nonneg=True, nugget=1e-4, length_scale=0.1,
        disp='default', isotropic=True)
    assert 'GPU:0' in model.spat.W.device, model.spat.W.device
    model.init_loadings(Y, X=X, sz=data['sz'], shrinkage=0.3)
    before = model.spat.W.numpy().copy()
    trainer = training.ModelTrainer(model, lr=0.001)
    print('TRAINING', dict(epochs=epochs, device=model.spat.W.device), flush=True)
    try:
        if witness:
            # A dispatch witness tests real native GPU updates, not convergence
            # of a two-epoch synthetic toy. The production train_model branch
            # below retains the archived early-stop/retry policy unchanged.
            losses = []
            batch = next(iter(ds))
            for i in range(2):
                loss = model.train_step(batch, trainer.optimizer, trainer.optimizer_k,
                    S=3, Ntot=n, chol=True)
                losses.append(float(loss.numpy()))
                assert np.isfinite(losses[-1])
                assert all(np.isfinite(v.numpy()).all() for v in model.trainable_variables)
            trainer.epoch.assign(2)
            trainer.loss['train'] = np.array([np.nan] + losses)
        else:
            trainer.train_model(ds, n, Dval=None, S=3, verbose=True, num_epochs=epochs,
                ckpt_freq=50, kernel_hp_update_freq=10, status_freq=10,
                span=100, tol=5e-5, pickle_freq=None, lr_reduce=0.5, maxtry=10)
        epochs_done = int(trainer.epoch.numpy())
        assert epochs_done > 0 and np.isfinite(trainer.loss['train'][1:epochs_done + 1]).all()
        checkpoint = trainer.ckpt.write(str(target / 'model_checkpoint'))
        # Exactly the same single posterior-draw extraction as nsf_getfactors;
        # do not choose draws by metrics or replace with a smoother mean.
        s = np.exp(model.spat.sample_latent_GP_funcs(X, S=1, chol=False).numpy()[0].T).astype(np.float32)
        z = np.exp(model.nsp.sample_latent_factors(S=1, idx=data['idx'], N=N).numpy()[0]).astype(np.float32)
        assert s.shape == z.shape == (N, 8)
        assert np.isfinite(s).all() and np.isfinite(z).all()
        np.save(target / 's.npy', s)
        np.save(target / 'z.npy', z)
        return dict(epochs_completed=epochs_done, converged=bool(trainer.converged),
            loss_last=float(trainer.loss['train'][epochs_done]), gpu_device=model.spat.W.device,
            initialization_spatial_autocorrelation_available=misc.spatial_neighbors is not None,
            max_loading_change=float(np.max(np.abs(model.spat.W.numpy() - before))),
            checkpoint=checkpoint,
            outputs={k: dict(path=str(target / (k + '.npy')), shape=[N, 8], sha256=sha(target / (k + '.npy'))) for k in ('s', 'z')})
    finally:
        np.savez(target / 'training_history.npz', **trainer.loss)


def prepare(dataset):
    import numpy as np
    import scanpy as sc
    from scipy import sparse
    from utils.preprocess import anndata_to_train_val
    cfg = DATASETS[dataset]
    target = OUT / 'input' / dataset
    marker = target / 'receipt.json'
    if marker.exists():
        rec = json.loads(marker.read_text())
        assert rec['status'] == 'PREPARED' and rec['input_sha256'] == sha(REPRO / cfg['path'])
        assert rec['prepared_sha256'] == sha(target / 'training.npz')
        print('prepared; verified reuse', dataset, flush=True)
        return
    target.mkdir(parents=True, exist_ok=True)
    path = REPRO / cfg['path']
    adata = sc.read_h5ad(path)
    assert adata.n_obs == cfg['n']
    obs = adata.obs_names.astype(str).to_numpy()
    raw_features = adata.n_vars
    if dataset in ('STG', 'WB'):
        if dataset == 'WB': adata.X = adata.layers['counts'].copy()
        sc.experimental.pp.recipe_pearson_residuals(adata, batch_key='batch',
            n_comps=49 if dataset == 'WB' else 50, inplace=True)
        adata = adata[:, adata.var['highly_variable']].copy()
        adata = adata[:, np.argsort(adata.var['highly_variable_rank'])].copy()
        sc.pp.normalize_total(adata)
        sc.pp.log1p(adata)
        if dataset == 'STG':
            xy = np.asarray(adata.obsm['spatial'], dtype=np.float64).copy()
            batches = list(adata.obs['batch'].astype(str).unique())
            assert len(batches) == 3
            xy[adata.obs['batch'].astype(str).eq(batches[0]).to_numpy()] -= 5000
            xy[adata.obs['batch'].astype(str).eq(batches[2]).to_numpy()] += 5000
            adata.obsm['spatial'] = xy
    else:
        raw = np.asarray(adata.layers['raw_intensity'])
        assert np.allclose(np.asarray(adata.X), np.arcsinh(raw / 5.0), rtol=1e-5, atol=1e-6)
        assert adata.obs['patients'].nunique() == 35 and adata.obs['patient_spot'].nunique() == 140
    data, _ = anndata_to_train_val(adata, layer=None, nfeat=None, train_frac=1.0,
                                    sz='constant', dtp='float32', flip_yaxis=False)
    assert np.isfinite(data['X']).all() and np.isfinite(data['Y']).all()
    assert np.array_equal(obs, adata.obs_names.astype(str).to_numpy())
    np.savez(target / 'training.npz', X=data['X'], Y=data['Y'])
    adata.obs.to_csv(target / 'obs.csv', index_label='obs_name')
    np.save(target / 'obs_names.npy', np.asarray(obs, dtype=str))
    np.save(target / 'var_names.npy', np.asarray(adata.var_names.astype(str), dtype=str))
    save_json(marker, dict(status='PREPARED', dataset=dataset, prepared_utc=now(),
        input=str(path), input_sha256=sha(path), prepared_sha256=sha(target / 'training.npz'),
        obs_names_sha256=sha(target / 'obs_names.npy'), shape=list(adata.shape),
        raw_n_features=raw_features, coordinates=cfg['coordinates'],
        preprocessing='archived RNA Pearson-HVG, normalize_total, log1p; CRC stored arcsinh(raw/5); native NSF rescale_spatial_coords',
        row_policy='all input rows retained in original order; labels never supplied to model'))
    print('PREPARED', dataset, adata.shape, flush=True)


def nonnegative_gpu(value):
    value = int(value)
    if value < 0:
        raise argparse.ArgumentTypeError('GPU index must be nonnegative')
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', required=True, choices=('prepare', 'witness', 'train'))
    parser.add_argument('--dataset', choices=tuple(DATASETS))
    parser.add_argument('--gpu', type=nonnegative_gpu, default=0)
    parser.add_argument('--seed', type=int, choices=range(10), default=0)
    args = parser.parse_args()
    configure(args)
    if args.phase == 'prepare':
        assert args.dataset
        prepare(args.dataset)
        return
    import numpy as np
    tf = gpu_setup(args)
    if args.phase == 'witness':
        target = OUT / 'environment_witness' / f'gpu{args.gpu}'
        target.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(20261014)
        X = rng.uniform(-2, 2, (256, 2)).astype(np.float32)
        Y = (0.2 + rng.gamma(2, 1, (256, 24))).astype(np.float32)
        rec = fit_model(X, Y, 2, 32, 0, target, witness=True)
        assert rec['max_loading_change'] > 0
        rec.update(status='PASS', witness='NSF_GPU_MODEL_WITNESS_PASS', gpu_physical=args.gpu,
                   finished_utc=now(), tensorflow=tf.__version__, script_sha256=sha(__file__))
        save_json(target / 'receipt.json', rec)
        print('NSF_GPU_MODEL_WITNESS_PASS', json.dumps(rec), flush=True)
        return
    assert args.dataset
    target = OUT / 'runs' / args.dataset / f'seed_{args.seed}'
    marker = target / 'receipt.json'
    if marker.exists():
        rec = json.loads(marker.read_text())
        if rec['status'] == 'COMPLETE':
            assert all(sha(o['path']) == o['sha256'] for o in rec['outputs'].values())
            print('complete verified; skip')
            return
        raise RuntimeError('Existing attempt preserved; use a separately named campaign for any retry')
    target.mkdir(parents=True, exist_ok=True)
    cfg = DATASETS[args.dataset]
    pre = OUT / 'input' / args.dataset
    inp = json.loads((pre / 'receipt.json').read_text())
    assert inp['prepared_sha256'] == sha(pre / 'training.npz')
    rec = dict(status='RUNNING', dataset=args.dataset, seed=args.seed, started_utc=now(),
        pid=os.getpid(), gpu_physical=args.gpu, input=inp, protocol=cfg,
        script_sha256=sha(__file__), seed_policy='Python + NumPy legacy + NSF sf.rng/cf.rng + TensorFlow all reset',
        reference_wrapper_sha256=sha(REPRO / 'benchmarking/nsf_run.py'),
        source_hashes={str(p): sha(p) for parent in ('models', 'utils') for p in (ROOT / 'nsf-paper' / parent).glob('*.py')},
        model=dict(likelihood='gau', nonnegative=True, L=16, T=8, batch_size=512,
                   nugget=1e-4, length_scale=0.1, learning_rate=0.001, S=3, maxtry=10),
        eligibility_note='Finite complete runs retained regardless of score; CRC archived raw-coordinate overlap disclosed; no automatic manuscript adoption')
    save_json(marker, rec)
    started = time.perf_counter()
    try:
        with np.load(pre / 'training.npz', allow_pickle=False) as loaded:
            X, Y = loaded['X'], loaded['Y']
        rec.update(fit_model(X, Y, cfg['epochs'], cfg['inducing'], args.seed, target))
        rec['status'] = 'COMPLETE'
    except BaseException as exc:
        rec.update(status='FAILED', error_type=type(exc).__name__, error=str(exc), traceback=traceback.format_exc())
        traceback.print_exc()
    rec.update(finished_utc=now(), elapsed_seconds=time.perf_counter() - started)
    save_json(marker, rec)
    print(rec['status'], args.dataset, args.seed, flush=True)
    if rec['status'] != 'COMPLETE': raise SystemExit(1)


if __name__ == '__main__': main()
