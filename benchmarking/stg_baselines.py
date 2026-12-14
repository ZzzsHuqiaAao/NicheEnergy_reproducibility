"""Fit STG Harmony or scVI on the reference-free prepared input."""
from __future__ import annotations

import argparse
from importlib.metadata import version
import os
from pathlib import Path

from model.benchmarking.common import record, seeds, verify_receipt, write


def fit(method, data, seed):
    if method == "Harmony":
        import harmonypy
        if version("harmonypy") != "0.0.10":
            raise RuntimeError("Use harmonypy==0.0.10 for the STG Harmony protocol")
        model = harmonypy.run_harmony(data.obsm["X_pca"].copy(), data.obs, ["batch"], random_state=seed)
        return model.Z_corr.T
    import scvi
    scvi.settings.seed = seed
    train = data.copy()
    scvi.model.SCVI.setup_anndata(train, batch_key="batch")
    model = scvi.model.SCVI(train, n_layers=2, n_latent=20)
    model.train(max_epochs=100, batch_size=512)
    return model.get_latent_representation(train)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("Harmony", "scVI"), required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=seeds, default="0-9")
    parser.add_argument("--gpu", default="0")
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu if args.method == "scVI" else ""
    if args.method == "Harmony":
        for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"]:
            os.environ[key] = "4"

    import numpy as np
    import scanpy as sc
    verify_receipt(args.prepared / "receipt.json")
    data = sc.read_h5ad(args.prepared / "input.h5ad")
    ids = np.array(data.obs_names, dtype=str)
    if data.shape != (14924, 3999) or not np.array_equal(ids, np.load(args.prepared / "obs_names.npy")):
        raise ValueError("Unexpected STG cohort, features or observation order")
    data.obs["batch"] = data.obs["batch"].astype(str).astype("category")
    if args.method == "Harmony":
        sc.pp.normalize_total(data, target_sum=1e4)
        sc.pp.log1p(data)
        sc.pp.scale(data, max_value=10)
        sc.pp.pca(data, n_comps=30, random_state=0)
    for seed in args.seeds:
        dest = args.output / args.method / "STG" / f"seed_{seed}"
        dest.mkdir(parents=True, exist_ok=False)
        details = dict(method=args.method, dataset="STG", seed=seed)
        try:
            embedding = np.asarray(fit(args.method, data, seed), dtype=np.float32)
            if embedding.shape != (len(ids), 30 if args.method == "Harmony" else 20) or not np.isfinite(embedding).all():
                raise ValueError("Invalid STG representation")
            np.save(dest / "obs_names.npy", ids, allow_pickle=False)
            np.save(dest / "embedding.npy", embedding, allow_pickle=False)
            outputs = [record(dest / name, dest) for name in ["obs_names.npy", "embedding.npy"]]
            write(dest / "receipt.json", dict(**details, status="COMPLETE", outputs=outputs))
        except Exception as exc:
            write(dest / "receipt.json", dict(**details, status="FAILED", error=str(exc)))
            raise


if __name__ == "__main__":
    main()
