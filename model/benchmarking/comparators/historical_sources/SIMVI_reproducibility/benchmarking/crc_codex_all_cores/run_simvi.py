from __future__ import annotations

import argparse
import gc
import os
import sys
import time

parser = argparse.ArgumentParser()
parser.add_argument("--gpu", required=True)
parser.add_argument("--seeds", default="0-9")
args = parser.parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(variable, "4")

sys.path.insert(0, "@WORKSPACE@/SIMVI")

import numpy as np
import scanpy as sc
import torch
from pytorch_lightning.utilities.seed import seed_everything

import simvi
from common import (
    DATA_H5AD,
    EMB_DIR,
    MANIFEST_DIR,
    TIMING_DIR,
    Phase,
    atomic_json,
    atomic_save_npy,
    base_receipt,
    finish_receipt,
    package_versions,
    parse_seed_range,
    receipt_outputs_complete,
    sha256_array,
    sha256_file,
    validate_embedding,
)
from benchmark_definitions import frozen_parameters
from simvi.model import SimVI


CONFIG = {
    "kl_weight": 1.0,
    "kl_gatweight": 0.01,
    "lam_mi": 1000,
    "permutation_rate": 0.5,
    "n_spatial": 20,
    "n_intrinsic": 20,
}


def main() -> None:
    shared_start = time.perf_counter()
    shared = base_receipt("SIMVI_shared", None, sys.argv)
    with Phase(shared, "load_input"):
        adata = sc.read_h5ad(DATA_H5AD)
        for column in ("batch", "graph_batch"):
            adata.obs[column] = adata.obs[column].astype(str).astype("category")
        x = np.asarray(adata.X.toarray() if hasattr(adata.X, "toarray") else adata.X, np.float32)
        adata.X = (x - x.min(axis=0)).astype(np.float32)
    with Phase(shared, "setup_anndata"):
        SimVI.setup_anndata(adata, layer=None, batch_key="batch")
    with Phase(shared, "graph_construction"):
        edge_index = SimVI.extract_edge_index(
            adata,
            batch_key="graph_batch",
            spatial_key="spatial",
            method="knn",
            n_neighbors=10,
        )
    groups = adata.obs["graph_batch"].astype(str).to_numpy()
    edges = edge_index.detach().cpu().numpy()
    cross_edges = int(np.sum(groups[edges[0]] != groups[edges[1]]))
    if cross_edges:
        raise RuntimeError(f"SIMVI graph has {cross_edges} cross-core edges")
    shared.update(
        packages=package_versions(["anndata", "numpy", "scanpy", "scvi-tools", "torch"]),
        simvi_module=simvi.__file__,
        n_obs=adata.n_obs,
        n_edges=int(edge_index.shape[1]),
        cross_core_edges=0,
        config=CONFIG,
    )
    shared["status"] = "complete"
    shared["total_seconds"] = time.perf_counter() - shared_start
    seed_label = args.seeds.replace("-", "_to_")
    shared_path = TIMING_DIR / "shared" / f"simvi_seeds_{seed_label}_pid{os.getpid()}.json"
    atomic_json(shared_path, shared)
    atomic_json(TIMING_DIR / "simvi_shared.json", shared)
    atomic_json(
        MANIFEST_DIR / "simvi_graph.json",
        {
            "n_edges": int(edge_index.shape[1]),
            "cross_core_edges": 0,
            "edge_index_array_sha256": sha256_array(edges),
        },
    )

    failures = []
    seeds = list(parse_seed_range(args.seeds))
    if any(seed > 9 for seed in seeds):
        raise ValueError("the frozen primary seed set is 0-9")
    for seed in seeds:
        parameters = frozen_parameters("SIMVI", seed)
        z_path = EMB_DIR / f"simvi_z{seed}.npy"
        s_path = EMB_DIR / f"simvi_s{seed}.npy"
        timing_path = TIMING_DIR / f"simvi_seed{seed}.json"
        if receipt_outputs_complete(
            timing_path,
            method="SIMVI",
            seed=seed,
            outputs=[(z_path, (adata.n_obs, 20)), (s_path, (adata.n_obs, 20))],
            required_top_level={"config": CONFIG},
            required_parameters=parameters,
        ):
            print(f"skip complete SIMVI seed {seed}", flush=True)
            continue
        started = time.perf_counter()
        receipt = base_receipt("SIMVI", seed, sys.argv)
        receipt.update(
            config=CONFIG,
            parameters=parameters,
            packages=shared.get("packages", {}),
            shared_setup_snapshot={
                "receipt_path": str(shared_path),
                "receipt_sha256": sha256_file(shared_path),
                "status": shared.get("status"),
                "input_h5ad_sha256": shared.get("input_h5ad_sha256"),
                "total_seconds": shared.get("total_seconds"),
                "phases_seconds": shared.get("phases_seconds", {}),
            },
        )
        error = None
        try:
            seed_everything(seed)
            torch.cuda.reset_peak_memory_stats()
            with Phase(receipt, "model_initialization"):
                model = SimVI(adata, **CONFIG)
            with Phase(receipt, "fit"):
                model.train(
                    edge_index,
                    max_epochs=100,
                    batch_size=500,
                    use_gpu=True,
                    mae_epochs=25,
                )
            with Phase(receipt, "inference"):
                z = validate_embedding(
                    model.get_latent_representation(
                        edge_index, representation_kind="intrinsic", give_mean=True
                    ),
                    adata.n_obs,
                    "SIMVI z",
                )
                s = validate_embedding(
                    model.get_latent_representation(
                        edge_index, representation_kind="interaction", give_mean=True
                    ),
                    adata.n_obs,
                    "SIMVI s",
                )
            with Phase(receipt, "save"):
                atomic_save_npy(z_path, z)
                atomic_save_npy(s_path, s)
            receipt["representation"] = {"z_shape": list(z.shape), "s_shape": list(s.shape)}
        except Exception as caught:
            import traceback

            traceback.print_exc()
            error = caught
            failures.append(seed)
        finish_receipt(receipt, timing_path, started, [z_path, s_path], error=error, torch_module=torch)
        if "model" in locals():
            del model
        gc.collect()
        torch.cuda.empty_cache()
    if failures:
        raise SystemExit(f"SIMVI failed seeds: {failures}")


if __name__ == "__main__":
    main()
