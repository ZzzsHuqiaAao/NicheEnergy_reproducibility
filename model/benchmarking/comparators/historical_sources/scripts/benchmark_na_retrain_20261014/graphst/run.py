#!/usr/bin/env python3
"""Fresh, receipt-bearing GraphST sparse-200 reruns; never adopt manuscript data.

The historical sparse module supplies preprocessing, graph construction and the
model.  This wrapper only isolates output, checks finiteness and records state.
The training objective and epoch count are unchanged from recovered seeds 0–2.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import subprocess
import time
import traceback

ROOT = Path("@WORKSPACE@")
OUT = ROOT / "results/benchmark_na_retrain_20261014/graphst"
HISTORICAL = ROOT / "SIMVI_reproducibility/analysis/whole_brain/run_graphst_wholebrain_scalable.py"
OLD_MANIFEST = ROOT / "results/wholebrain_fine_ccf_20260824/graphst/graphst_wholebrain_manifest.json"


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def configure(gpu):
    if gpu is not None and gpu not in (1, 2, 3, 4):
        raise ValueError("Only physical GPU 1–4 is authorized")
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = "" if gpu is None else str(gpu)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[key] = "4"
    for key, name in (("NUMBA_CACHE_DIR", "numba"), ("MPLCONFIGDIR", "mpl")):
        path = OUT / "cache" / name
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)


def versions():
    import h5py
    import numpy
    import scanpy
    import scipy
    import sklearn
    import torch
    return {"python": sys.version, **{m.__name__: m.__version__ for m in
            (h5py, numpy, scanpy, scipy, sklearn, torch)}}


def prepare(module):
    import numpy as np
    import scipy.sparse as sp
    import torch
    prepared = OUT / "input"
    prepared.mkdir(parents=True, exist_ok=True)
    with (prepared / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        receipt_path = prepared / "receipt.json"
        if receipt_path.exists():
            receipt = json.loads(receipt_path.read_text())
            assert receipt["historical_source_sha256"] == sha(HISTORICAL)
            assert receipt["status"] == "PREPARED"
            for path, digest in receipt["outputs"].items():
                assert sha(path) == digest, path
            return receipt
        started = time.monotonic()
        old = json.loads(OLD_MANIFEST.read_text())
        input_hash = sha(module.H5AD)
        assert input_hash == old["input_h5ad_sha256"], "Historical input file changed"
        counts, coords, ids, sections, genes = module.load_data()
        features, hvg = module.preprocess_features(counts, ids, genes)
        assert features.shape == (122564, 1000)
        adjacency, readout, graph = module.build_graph(coords, sections, 3, torch.device("cpu"))
        assert graph["cross_section_directed_edges"] == 0
        assert graph["directed_edges"] == old["graph"]["directed_edges"]
        assert graph["symmetric_edges_including_self"] == old["graph"]["symmetric_edges_including_self"]
        outputs = []
        for name, arr in (("features", features), ("obs_names", ids.astype(str)),
                          ("sections", sections.astype(str)), ("coords", coords),
                          ("feature_names", hvg.astype(str))):
            path = prepared / f"{name}.npy"
            np.save(path, arr, allow_pickle=False)
            outputs.append(path)
        for name, tensor in (("adjacency", adjacency), ("readout", readout)):
            idx = tensor.indices().numpy()
            matrix = sp.csr_matrix((tensor.values().numpy(), (idx[0], idx[1])), shape=tensor.shape)
            path = prepared / f"{name}.npz"
            sp.save_npz(path, matrix)
            outputs.append(path)
        # Compare row identity and HVGs to the prior run, not only dimensions.
        prior = np.load(old["row_metadata_file"], allow_pickle=True)
        assert np.array_equal(ids.astype(str), prior["obs_name"].astype(str))
        assert np.array_equal(sections.astype(str), prior["section"].astype(str))
        assert np.array_equal(hvg.astype(str), prior["feature_name"].astype(str))
        receipt = dict(status="PREPARED", prepared_at=now(), elapsed_seconds=time.monotonic()-started,
                       input_file=str(module.H5AD), input_sha256=input_hash,
                       historical_source=str(HISTORICAL), historical_source_sha256=sha(HISTORICAL),
                       wrapper_source_sha256=sha(__file__), shape=list(features.shape), graph=graph,
                       labels_used_during_training=[], versions=versions(),
                       outputs={str(p): sha(p) for p in outputs})
        write_json(receipt_path, receipt)
        return receipt


def require_gpu(torch):
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Exactly one selected CUDA device is required; CPU fallback forbidden")
    return torch.device("cuda:0")


def train(module, seed, gpu):
    import numpy as np
    import scipy.sparse as sp
    import torch
    from torch.nn import functional as F
    run_dir = OUT / "runs" / f"seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    receipt_path = run_dir / "train_receipt.json"
    if receipt_path.exists() or (run_dir / "started.json").exists():
        raise RuntimeError(f"Refuse to overwrite attempted seed: {run_dir}")
    started = time.monotonic()
    base = dict(method="GraphST", dataset="WB", seed=seed, physical_gpu=gpu,
                pid=os.getpid(), started_at=now(), wrapper_sha256=sha(__file__),
                historical_source_sha256=sha(HISTORICAL), labels_used_during_training=[],
                protocol=dict(epochs=200, knn=3, hidden=64, learning_rate=.001,
                              weight_decay=0., alpha_feature=10., beta_contrastive=1.,
                              datatype="Slide", section_blocked=True,
                              representation="L2-normalized feature-space reconstruction, then PCA30(random_state=0)"))
    write_json(run_dir / "started.json", base)
    try:
        device = require_gpu(torch)
        input_receipt = prepare(module)
        prepared = OUT / "input"
        features_np = np.load(prepared / "features.npy")
        features = torch.as_tensor(features_np, dtype=torch.float32, device=device)
        adjacency = module.scipy_to_torch_sparse(sp.load_npz(prepared / "adjacency.npz"), device)
        readout = module.scipy_to_torch_sparse(sp.load_npz(prepared / "readout.npz"), device)
        module.set_seed(seed)
        torch.set_num_threads(4)
        torch.cuda.reset_peak_memory_stats()
        labels = torch.cat([torch.ones(len(features), 1, device=device),
                            torch.zeros(len(features), 1, device=device)], dim=1)
        model = module.SparseGraphST(features.shape[1], hidden=64, readout=readout).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=0.)
        bce = torch.nn.BCEWithLogitsLoss()
        training_start = time.monotonic()
        model.train()
        with (run_dir / "loss.csv").open("w", newline="") as log:
            fields = ["seed", "epoch", "loss", "feature_loss", "contrastive_loss"]
            writer = csv.DictWriter(log, fieldnames=fields)
            writer.writeheader()
            for epoch in range(200):
                permutation = torch.randperm(features.shape[0], device=device)
                augmented = features[permutation]
                hidden, reconstructed, logits, logits_aug = model(features, augmented, adjacency)
                feature_loss = F.mse_loss(features, reconstructed)
                contrastive_loss = bce(logits, labels) + bce(logits_aug, labels)
                loss = 10. * feature_loss + contrastive_loss
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError(f"Non-finite loss at epoch {epoch+1}")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if not all(bool(torch.isfinite(p.grad).all()) for p in model.parameters()):
                    raise FloatingPointError(f"Non-finite gradient at epoch {epoch+1}")
                optimizer.step()
                row = dict(seed=seed, epoch=epoch+1, loss=float(loss.detach().cpu()),
                           feature_loss=float(feature_loss.detach().cpu()),
                           contrastive_loss=float(contrastive_loss.detach().cpu()))
                writer.writerow(row)
                log.flush()
                if epoch == 0 or (epoch+1) % 10 == 0:
                    print(json.dumps(row), flush=True)
        torch.cuda.synchronize()
        training_seconds = time.monotonic() - training_start
        model.eval()
        with torch.no_grad():
            hidden, reconstructed = model.encode(features, adjacency)
            official = F.normalize(reconstructed, p=2, dim=1)
            outputs = {"hidden64.npy": hidden.detach().cpu().numpy(),
                       "reconstruction.npy": reconstructed.detach().cpu().numpy(),
                       "reconstruction_l2.npy": official.detach().cpu().numpy()}
        for name, values in outputs.items():
            if not np.isfinite(values).all():
                raise FloatingPointError(f"Non-finite output: {name}")
            np.save(run_dir / name, values.astype(np.float32), allow_pickle=False)
        np.save(run_dir / "obs_names.npy", np.load(prepared / "obs_names.npy"), allow_pickle=False)
        torch.save(dict(model={k:v.detach().cpu() for k,v in model.state_dict().items()},
                        optimizer=optimizer.state_dict(), epoch=200, seed=seed,
                        torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state()),
                   run_dir / "checkpoint.pt")
        # Fit PCA in the SAME sklearn environment as the historical recovery
        # scorer (1.7.2), not GraphST's older sklearn (1.6.1).
        postprocess = Path(__file__).parent / "postprocess.py"
        subprocess.run(["@ENV_ROOT@/pyg_benchmark/bin/python",
                        str(postprocess), "--seed", str(seed)], check=True)
        paths = [run_dir / n for n in (*outputs, "obs_names.npy", "checkpoint.pt", "loss.csv")]
        paths += [run_dir / n for n in ("embedding.npy", "pca_model.npz", "pca_receipt.json")]
        receipt = dict(**base, status="TRAINED", finished_at=now(),
                       elapsed_seconds=time.monotonic()-started, training_seconds=training_seconds,
                       peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
                       gpu_device=torch.cuda.get_device_name(0), versions=versions(),
                       input_receipt_sha256=sha(prepared / "receipt.json"),
                       input_sha256=input_receipt["input_sha256"], final_loss=row,
                       reconstruction_shape=list(outputs["reconstruction_l2.npy"].shape),
                       shape=[122564, 30], scoring_embedding=str(run_dir / "embedding.npy"),
                       pca_source_sha256=sha(postprocess),
                       outputs={str(p): sha(p) for p in paths})
        write_json(receipt_path, receipt)
        print(json.dumps({"status":"TRAINED", "receipt":str(receipt_path)}), flush=True)
    except BaseException as exc:
        write_json(receipt_path, dict(**base, status="FAILED", finished_at=now(),
                                     elapsed_seconds=time.monotonic()-started,
                                     error_type=type(exc).__name__, error=str(exc), traceback=traceback.format_exc()))
        raise


def witness(module, gpu):
    import numpy as np
    import torch
    from torch.nn import functional as F
    device = torch.device("cpu") if gpu is None else require_gpu(torch)
    torch.set_num_threads(4)
    module.set_seed(13)
    coords = np.random.default_rng(13).normal(size=(144, 2)).astype(np.float32)
    sections = np.repeat(["a", "b", "c"], 48)
    adjacency, readout, graph = module.build_graph(coords, sections, 3, device)
    sparse = module.SparseGraphST(20, 8, readout).to(device)
    dense_path = Path(sys.prefix) / "lib/python3.9/site-packages/GraphST/model.py"
    dense_module = load_module("graphst_dense_witness", dense_path)
    dense = dense_module.Encoder(20, 8, readout.to_dense()).to(device)
    pairs = [(sparse.weight1, dense.weight1), (sparse.weight2, dense.weight2),
             (sparse.discriminator.bilinear.weight, dense.disc.f_k.weight),
             (sparse.discriminator.bilinear.bias, dense.disc.f_k.bias)]
    with torch.no_grad():
        for a, b in pairs:
            b.copy_(a)
    features = torch.randn(144, 20, device=device)
    augmented = features[torch.randperm(144, device=device)]
    labels = torch.stack([torch.ones(144, device=device), torch.zeros(144, device=device)], dim=1)
    def loss(outputs):
        return (10 * F.mse_loss(outputs[1], features) +
                F.binary_cross_entropy_with_logits(outputs[2], labels) +
                F.binary_cross_entropy_with_logits(outputs[3], labels))
    left, right = sparse(features, augmented, adjacency), dense(features, augmented, adjacency.to_dense())
    errors = []
    for a, b in zip(left, right):
        torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-5)
        errors.append(float((a-b).abs().max()))
    sparse_loss, dense_loss = loss(left), loss(right)
    sparse_loss.backward()
    dense_loss.backward()
    for a, b in pairs:
        torch.testing.assert_close(a.grad, b.grad, atol=2e-6, rtol=2e-5)
    optimizer = torch.optim.Adam(sparse.parameters(), lr=.001)
    before = sparse.weight1.detach().clone()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    next_loss = loss(sparse(features, augmented, adjacency))
    next_loss.backward()
    optimizer.step()
    delta = float((before-sparse.weight1).abs().max())
    assert delta > 0 and bool(torch.isfinite(next_loss))
    rec = dict(status="GRAPHST_SPARSE_MODEL_WITNESS_PASS", device=str(device),
               physical_gpu=gpu, pid=os.getpid(), recorded_at=now(), updates=2,
               max_parameter_change=delta, final_loss=float(next_loss), output_errors=errors,
               source_sha256=sha(__file__), historical_source_sha256=sha(HISTORICAL),
               graph=graph, versions=versions(),
               scope="144 synthetic cells, matched sparse/dense objective and gradients; two genuine optimizer updates, not a benchmark result")
    write_json(OUT / "environment_witness" / ("cpu.json" if gpu is None else f"gpu{gpu}.json"), rec)
    print(json.dumps(rec, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["prepare", "witness", "train"], required=True)
    parser.add_argument("--seed", type=int, choices=range(10), default=0)
    parser.add_argument("--gpu", type=int, choices=[1, 2, 3, 4])
    args = parser.parse_args()
    if args.phase == "train" and args.gpu is None:
        parser.error("--gpu is required for full training")
    configure(args.gpu)
    module = load_module("historical_graphst_sparse", HISTORICAL)
    if args.phase == "prepare":
        print(json.dumps(prepare(module), indent=2), flush=True)
    elif args.phase == "witness":
        witness(module, args.gpu)
    else:
        train(module, args.seed, args.gpu)


if __name__ == "__main__":
    main()
